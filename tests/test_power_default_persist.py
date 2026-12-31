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
import re
import shutil
import subprocess
import time
from pathlib import Path
from types import MappingProxyType
from unittest.mock import MagicMock, patch

import pytest
import yaml
from rich.console import Console

from srtctl.cli import submit
from srtctl.contract.failures import SrtFailure
from srtctl.core.config import load_cluster_config, load_config
from srtctl.core.lockfile import (
    _LOCK_COMMENT,
    _strip_lock_section,
    build_lock_section,
    compare_power_default,
    generate_reproduction_report,
    verify_lock_integrity,
    write_lockfile,
)
from srtctl.core.power.contract import Reason
from srtctl.core.power_default import RUNTIME_CONFIG_HEADER, PowerDefaultDecision, prepare_power_default
from srtctl.core.processes import ProcessRegistry
from srtctl.core.schema import TelemetryExporterConfig
from srtctl.core.telemetry_defaults import TABLE_RELATIVE_PATH
from srtctl.mock import MockOptions, run_mock_sweep

REPO_TABLE = Path(__file__).resolve().parents[1] / TABLE_RELATIVE_PATH
SUBMIT_GPU_IMAGE = "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless"
# The exporter image the shipped row names for the GPU and the NVSwitch leg.
ROW_IMAGE = "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless"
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

    def hostile(self, *, binary: bool = False) -> None:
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
            binary=binary,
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


def _job_runs(job_dir: Path) -> Path:
    """The config file the job's sbatch script hands to do_sweep."""
    (name,) = re.findall(r'do_sweep "\$\{OUTPUT_DIR\}/([^"]+)"', (job_dir / "sbatch_script.sh").read_text())
    return job_dir / name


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
    "nvswitch-off": ({"default_nvswitch_exporter": None}, True, {}, (True, True, True), None),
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

    if applied and (gpu or cpu):
        # NVSwitch power is on with the row's exporter unless srtslurm.yaml wrote a null.
        assert record["power_default"]["nvswitch"] == (block["nvswitch_exporter"] is not None)
        assert block["nvswitch_exporter"] in (None, {"container_image": ROW_IMAGE, "port": 9403, "kind": "dcgm"})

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
        (render_dir / "config_resolved.yaml").write_text(RUNTIME_CONFIG_HEADER + "stale: true\n")
        (render_dir / "config_old.yaml").write_text(RUNTIME_CONFIG_HEADER + "stale: true\n")

        _apply(submit.submit_single, config_path=path, render_dir=render_dir)

        assert not (render_dir / "config_old.yaml").exists()
        placement = json.loads((render_dir / "render.json").read_text())
        _assert_job_keeps_the_decision(render_dir / "config_resolved.yaml", placement, host, expected, reason)


# (checkout has the binary, recipe overrides, failure code, message fragments)
FAILING = {
    "no-binary": (False, {}, "setup_incomplete", ("bin/cpu-power-exporter", "make setup ARCH=<compute_arch>")),
    "tachometer-subdir": (
        True,
        {"observability": {"tachometer": {"storage_subdir": "power"}}},
        "recipe_invalid",
        ("observability.tachometer.storage_subdir and telemetry.storage_subdir must be different",),
    ),
    "bad-tuning": (
        True,
        {"telemetry": {"collect_interval_ms": 0}},
        "recipe_invalid",
        ("telemetry.collect_interval_ms must be positive", "in the recipe's telemetry block"),
    ),
}


@pytest.mark.parametrize("problem", list(FAILING))
class TestADefaultThatCannotRunFailsTheSubmit:
    """What the submitter can fix is an error on every submit path; nothing is submitted or written."""

    def _recipe_file(self, host, tmp_path, problem, **extra) -> tuple[Path, str, tuple[str, ...]]:
        binary, overrides, code, fragments = FAILING[problem]
        host.configure({}, binary=binary)
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump({**_recipe(), **overrides, **extra}))
        return path, code, fragments

    @staticmethod
    def _assert_failure(raised, code, fragments) -> None:
        message = str(raised.value)
        assert "power telemetry default cannot run" in message
        assert all(fragment in message for fragment in fragments), message
        assert raised.value.code.value == code

    def test_plain_submit(self, problem, host, tmp_path):
        path, code, fragments = self._recipe_file(host, tmp_path, problem)
        with pytest.raises(SrtFailure) as raised:
            _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "out")
        self._assert_failure(raised, code, fragments)
        assert not (tmp_path / "out").exists()

    def test_dry_run(self, problem, host, tmp_path):
        path, code, fragments = self._recipe_file(host, tmp_path, problem)
        with pytest.raises(SrtFailure) as raised:
            submit.submit_single(config_path=path, dry_run=True, enforce_preflight=False)
        self._assert_failure(raised, code, fragments)

    def test_render(self, problem, host, tmp_path):
        path, code, fragments = self._recipe_file(host, tmp_path, problem)
        with pytest.raises(SrtFailure) as raised:
            _apply(submit.submit_single, config_path=path, render_dir=tmp_path / "rendered")
        self._assert_failure(raised, code, fragments)
        assert not (tmp_path / "rendered" / "config_resolved.yaml").exists()

    def test_sweep(self, problem, host, tmp_path):
        path, code, fragments = self._recipe_file(host, tmp_path, problem, sweep={"conc": [4, 8]})
        document = yaml.safe_load(path.read_text())
        document["benchmark"]["concurrencies"] = "{conc}"
        path.write_text(yaml.safe_dump(document))
        with pytest.raises(SrtFailure) as raised:
            _apply(submit.submit_sweep, path, output_dir=tmp_path / "out")
        self._assert_failure(raised, code, fragments)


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


class TestResubmit:
    """A runtime config or lockfile submitted again runs the legs decided on that submit."""

    CLUSTER = MappingProxyType({"default_gpu_exporter": {"container_image": SUBMIT_GPU_IMAGE, "port": 9401}})

    def _first_job(self, host, tmp_path) -> tuple[Path, Path, dict]:
        host.configure(dict(self.CLUSTER), binary=True)
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe()))
        (record,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "first")
        job_dir = Path(record["output_dir"])
        runtime = Path(record["runtime_config_path"])
        assert _legs(load_config(runtime)) == (True, True, True)
        metadata = json.loads((job_dir / f"{record['slurm_job_id']}.json").read_text())
        return job_dir, runtime, metadata["power_default"]

    @staticmethod
    def _assert_fails_for_the_binary(raised) -> None:
        assert raised.value.code.value == "setup_incomplete"
        assert "bin/cpu-power-exporter" in str(raised.value) and "make setup ARCH=<compute_arch>" in str(raised.value)

    def test_a_resubmitted_runtime_config_runs_the_same_legs(self, host, tmp_path):
        _job_dir, runtime, first_record = self._first_job(host, tmp_path)

        (record,) = _apply(submit.submit_single, config_path=runtime, output_dir=tmp_path / "second")

        job_dir = Path(record["output_dir"])
        runs = _job_runs(job_dir)
        assert Path(record["runtime_config_path"]) == runs
        text = runs.read_text()
        assert text.startswith(RUNTIME_CONFIG_HEADER) and text.count(RUNTIME_CONFIG_HEADER) == 1
        metadata = json.loads((job_dir / f"{record['slurm_job_id']}.json").read_text())
        assert metadata["power_default"] == first_record
        assert load_config(runs).telemetry == load_config(runtime).telemetry

    def test_a_resubmitted_runtime_config_fails_on_a_host_that_cannot_run_a_leg(self, host, tmp_path):
        """The block is srtctl's (``origin: default``), so this host's checks run on it again."""
        _job_dir, runtime, _record = self._first_job(host, tmp_path)
        host.configure(dict(self.CLUSTER), binary=False)

        with pytest.raises(SrtFailure) as raised:
            _apply(submit.submit_single, config_path=runtime, output_dir=tmp_path / "second")
        self._assert_fails_for_the_binary(raised)

    def test_a_rendered_runtime_config_fails_on_a_host_that_cannot_run_a_leg(self, host, tmp_path):
        _job_dir, runtime, _record = self._first_job(host, tmp_path)
        host.configure(dict(self.CLUSTER), binary=False)

        with pytest.raises(SrtFailure) as raised:
            _apply(submit.submit_single, config_path=runtime, render_dir=tmp_path / "rendered")
        self._assert_fails_for_the_binary(raised)

    def test_a_resubmitted_lockfile_fails_on_a_host_that_cannot_run_a_leg(self, host, tmp_path):
        first_dir, runtime, first_record = self._first_job(host, tmp_path)
        assert write_lockfile(first_dir, load_config(runtime), recipe_path=runtime, power_default=first_record)
        host.configure(dict(self.CLUSTER), binary=False)

        with pytest.raises(SrtFailure) as raised:
            _apply(submit.submit_single, config_path=first_dir / "recipe.lock.yaml", output_dir=tmp_path / "second")
        self._assert_fails_for_the_binary(raised)

    def test_a_resubmitted_lockfile_carries_the_lock_section_over(self, host, tmp_path):
        first_dir, runtime, first_record = self._first_job(host, tmp_path)
        assert write_lockfile(first_dir, load_config(runtime), recipe_path=runtime, power_default=first_record)

        (record,) = _apply(
            submit.submit_single, config_path=first_dir / "recipe.lock.yaml", output_dir=tmp_path / "second"
        )

        job_dir = Path(record["output_dir"])
        metadata = json.loads((job_dir / f"{record['slurm_job_id']}.json").read_text())
        assert metadata["power_default"] == first_record
        # The lock section is carried over untouched: the original run's record, still intact.
        lock = yaml.safe_load(_job_runs(job_dir).read_text())["lock"]
        assert verify_lock_integrity(lock) and lock["resolved"]["power_default"] == first_record


class TestBareEnabledTrueIsPinned:
    """``enabled: true`` where the default does not apply: the job must not fill the default later."""

    def test_the_job_runs_the_recipes_own_block_after_the_table_gains_a_row(self, host, tmp_path):
        host.configure({"default_gpu_exporter": {"container_image": SUBMIT_GPU_IMAGE, "port": 9401}}, binary=False)
        recipe = _recipe(gpu_type="mi355x", telemetry={"enabled": True, "startup_timeout_seconds": 60})
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(recipe))

        (record,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "out")

        job_dir = Path(record["output_dir"])
        runs = _job_runs(job_dir)
        assert runs == job_dir / "config_resolved.yaml" == Path(record["runtime_config_path"])
        assert yaml.safe_load((job_dir / "config.yaml").read_text()) == recipe
        text = runs.read_text()
        assert text.startswith(RUNTIME_CONFIG_HEADER)
        block = yaml.safe_load(text)["telemetry"]
        assert block == {
            "enabled": True,
            "startup_timeout_seconds": 60,
            "dcgm_exporter": {"container_image": SUBMIT_GPU_IMAGE, "port": 9401, "kind": "dcgm"},
            "cpu_power_exporter": None,
            "nvswitch_exporter": None,
        }
        assert "\n  cpu_power_exporter: null\n" in text and "\n  nvswitch_exporter: null\n" in text
        metadata = json.loads((job_dir / f"{record['slurm_job_id']}.json").read_text())
        power_default = metadata["power_default"]
        assert (power_default["applied"], power_default["gpu"], power_default["cpu"]) == (False, True, False)
        assert any("is in no row of" in reason for reason in power_default["reasons"]), power_default

        host.hostile()  # the table the job would find has a row for this GPU type, and another exporter
        job_config = load_config(runs)
        assert job_config.telemetry.origin is None
        assert _legs(job_config) == (True, True, False)
        assert job_config.telemetry.dcgm_exporter.container_image == SUBMIT_GPU_IMAGE
        assert job_config.telemetry.startup_timeout_seconds == 60.0


class TestRenderDirCleanup:
    def test_only_runtime_configs_srtctl_wrote_are_removed(self, host, tmp_path):
        host.configure({})
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe()))
        render_dir = tmp_path / "recipes"
        render_dir.mkdir()
        (render_dir / "config_mine.yaml").write_text("name: mine\n")  # the user's own file
        (render_dir / "config_old.yaml").write_text(RUNTIME_CONFIG_HEADER + "name: old\n")

        _apply(submit.submit_single, config_path=path, render_dir=render_dir)

        assert (render_dir / "config_mine.yaml").read_text() == "name: mine\n"
        assert not (render_dir / "config_old.yaml").exists()
        assert (render_dir / "config_resolved.yaml").read_text().startswith(RUNTIME_CONFIG_HEADER)

    def test_a_variant_that_chose_its_own_power_is_marked_and_removed_by_the_next_render(self, host, tmp_path):
        host.configure({})
        base = {key: value for key, value in _recipe(telemetry={"enabled": False}).items() if key != "schema"}
        override = tmp_path / "override.yaml"
        override.write_text(f"schema: 2\n{yaml.safe_dump({'base': base})}override_small:\n  name: power-small\n")
        render_dir = tmp_path / "rendered"

        _apply(submit.submit_override, override, selector="override_small", render_dir=render_dir)

        variant = render_dir / "config_small.yaml"
        assert _job_runs(render_dir) == variant
        assert variant.read_text().startswith("# Written by srtctl at submit.")
        assert load_config(variant).name == "power-small"

        plain = tmp_path / "recipe.yaml"
        plain.write_text(yaml.safe_dump(_recipe()))
        _apply(submit.submit_single, config_path=plain, render_dir=render_dir)
        assert not variant.exists()


class TestDuplicateKeyRecipe:
    """The runtime config is the recipe rewritten with comments kept; that reader rejects duplicate keys."""

    def test_a_duplicate_key_is_reported_as_a_recipe_error_naming_the_file_and_key(self, host, tmp_path):
        host.configure({})
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe()) + "name: again\n")

        with pytest.raises(SrtFailure) as raised:
            _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "out")

        message = str(raised.value)
        assert raised.value.code.value == "recipe_invalid"
        assert str(path) in message and 'duplicate key "name"' in message and "line 19" in message
        assert "while constructing a mapping" not in message and "\n" not in message

    def test_prepare_power_default_names_the_source_it_was_given(self, host, tmp_path):
        host.configure({})
        text = yaml.safe_dump(_recipe()) + "name: again\n"
        path = tmp_path / "recipe.yaml"
        path.write_text(text)
        with pytest.raises(SrtFailure, match='recipe.yaml: .*duplicate key "name"'):
            prepare_power_default(text, load_config(path), preflight=True, cluster_config={}, source=path)


class TestPreflightOff:
    def test_a_missing_local_image_fails_with_preflight_on_and_is_kept_with_it_off(self, host, tmp_path):
        host.configure({"default_gpu_exporter": {"container_image": "/missing/dcgm.sqsh", "port": 9401}})
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe()))

        with pytest.raises(SrtFailure) as raised:
            _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "on")
        assert raised.value.code.value == "preflight_failed"
        assert "'/missing/dcgm.sqsh' is a local container path" in str(raised.value)
        assert "--no-preflight" in str(raised.value)
        (off,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "off", preflight_on=False)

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
        assert "power_default" in output and "GPU power off, CPU power on, NVSwitch power on" in output
        assert "GPU power skipped: telemetry requires benchmark.type" in output

    @pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "apply"])
    def test_deciding_does_not_repeat_the_load_warnings(self, dry_run, host, tmp_path, caplog):
        # The GPU leg is dropped by the benchmark, which the load warns about.
        host.configure({})
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe(benchmark={"type": "sglang-bench"})))

        with caplog.at_level("WARNING", logger="srtctl.core.schema"):
            if dry_run:
                submit.submit_single(config_path=path, dry_run=True, enforce_preflight=False)
            else:
                (record,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "out")
                metadata = json.loads((Path(record["output_dir"]) / f"{record['slurm_job_id']}.json").read_text())
                assert (metadata["power_default"]["gpu"], metadata["power_default"]["cpu"]) == (False, True)

        sidecar = [r for r in caplog.records if "Sidecar mode is recommended" in r.getMessage()]
        assert len(sidecar) == 1
        dropped = [r for r in caplog.records if "GPU power skipped" in r.getMessage()]
        assert len(dropped) == 1

    def test_a_sweep_dry_run_decides_every_point(self, host, tmp_path, capsys):
        host.configure({"default_nvswitch_exporter": None})
        recipe = _recipe()
        recipe["benchmark"] = {**recipe["benchmark"], "concurrencies": "{conc}"}
        path = tmp_path / "sweep.yaml"
        path.write_text(yaml.safe_dump({**recipe, "sweep": {"conc": [4, 8]}}))

        submit.submit_sweep(path, dry_run=True)

        output = " ".join(capsys.readouterr().out.split())
        assert output.count("power default applied (GPU power on, CPU power on, NVSwitch power off)") == 2
        written = sorted((host.cwd / "dry-runs").glob("*/job_*/config_resolved.yaml"))
        assert len(written) == 2
        assert yaml.safe_load(written[0].read_text())["telemetry"]["nvswitch_exporter"] is None


class TestLockfile:
    def _job(self, host, tmp_path) -> tuple[Path, Path, dict]:
        host.configure({})
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe(benchmark={"type": "sglang-bench"})))  # GPU power is dropped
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
        assert _legs(resubmitted) == _legs(config) == (True, False, True)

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

    def test_the_reproduction_report_compares_nvswitch(self):
        prev = PowerDefaultDecision(True, ("GPU", "CPU", "NVSwitch")).to_dict()
        new = PowerDefaultDecision(True, ("GPU", "CPU"), ("NVSwitch power skipped: x",)).to_dict()

        lines, issues = compare_power_default(prev, new)

        assert issues == ["power_default.nvswitch: True -> False"]
        assert "  !!  nvswitch: True != False" in lines
        assert compare_power_default(prev, prev) == (
            [
                "Power default:",
                "  OK  applied: True == True",
                "  OK  gpu: True == True",
                "  OK  cpu: True == True",
                "  OK  nvswitch: True == True",
            ],
            [],
        )

    def test_a_previous_run_without_a_record_is_one_line_and_no_issue(self):
        """Every lockfile written before the power default has no record."""
        new = PowerDefaultDecision(False, (), ("gpu_type 'mi355x' is in no row of t.yaml",)).to_dict()

        lines, issues = compare_power_default(None, new)

        assert issues == []
        assert lines == [
            "Power default:",
            "  --  the previous run has no power default record; nothing to compare",
            "      current reason: gpu_type 'mi355x' is in no row of t.yaml",
        ]
        assert not any("!!" in line for line in lines)


class TestTheJobLogsAndLocksTheDecision:
    def test_do_sweep_logs_the_decision_once_and_writes_it_into_the_lockfile(self, host, tmp_path, caplog):
        from srtctl.mock import MockOptions, run_mock_sweep

        host.configure(
            {
                "default_gpu_exporter": {"container_image": SUBMIT_GPU_IMAGE, "port": 9401},
                "default_nvswitch_exporter": None,
            }
        )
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

        host.hostile(binary=True)  # the mock decides again as apply would, so this host needs the binary too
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
        assert logged[0].startswith("Power telemetry default: applied (GPU power on, CPU power on, NVSwitch power off)")
        lock = yaml.safe_load((job_dir / "recipe.lock.yaml").read_text())
        assert lock["lock"]["resolved"]["power_default"]["nvswitch"] is False
        assert lock["telemetry"]["nvswitch_exporter"] is None
        assert lock["telemetry"]["startup_timeout_seconds"] == 0.2  # the submit's block, not the hostile table's


class TestStageFollowsTheDecision:
    def _harness(self, tmp_path, **telemetry):
        from tests.test_telemetry import _dcgm_power, _make_config, _power_harness, _sa_bench, _worker

        harness = _power_harness(tmp_path, [_worker("node-a", range(4))])
        harness.config = _make_config(telemetry=_dcgm_power(required=False, **telemetry), benchmark=_sa_bench())
        return harness

    def test_a_missing_nvswitch_image_is_not_launched(self, tmp_path, caplog):
        exporter = TelemetryExporterConfig(container_image=str(tmp_path / "missing.sqsh"), port=9403)
        harness = self._harness(tmp_path, nvswitch_exporter=exporter)
        with (
            patch("srtctl.cli.mixins.telemetry_stage.start_srun_process") as srun,
            patch("srtctl.cli.mixins.telemetry_stage.NvSwitchPowerCollector.start") as start,
        ):
            harness.start_nvswitch_power_telemetry(ProcessRegistry(job_id="12345"))
            harness.finalize_nvswitch_power_telemetry()
        srun.assert_not_called()
        start.assert_not_called()
        assert "NVSwitch power exporter not started" in caplog.text

    def test_an_eval_only_job_gives_the_tachometer_no_power_exporter_target(self, tmp_path, monkeypatch):
        harness = self._harness(tmp_path)
        assert [target.node for target in harness._power_exporter_targets()] == ["node-a"]
        monkeypatch.setenv("EVAL_ONLY", "true")
        assert harness._power_exporter_targets() == []


class TestAMockRunsTheSubmitDecision:
    """A runtime config was decided at submit; the mock runs it, whatever images this host holds."""

    IMAGE_ON_THE_NODES = MappingProxyType({"container_image": "/nodes/only/dcgm.sqsh", "port": 9401})

    def _files(self, tmp_path) -> dict:
        (tmp_path / "model").mkdir()
        (tmp_path / "image.sqsh").touch()
        return {"path": str(tmp_path / "model"), "container": str(tmp_path / "image.sqsh"), "precision": "bf16"}

    def _submit(self, host, tmp_path, **cluster) -> Path:
        host.configure(cluster)
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe(model=self._files(tmp_path))))
        (record,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "out", preflight_on=False)
        return Path(record["runtime_config_path"])

    def test_a_submit_with_preflight_off_can_be_mocked_without_waiting(self, host, tmp_path):
        runtime = self._submit(host, tmp_path, default_gpu_exporter=dict(self.IMAGE_ON_THE_NODES))
        options = MockOptions(child_duration_s=0.0, phase_pause_s=0.0)
        started = time.monotonic()
        assert run_mock_sweep(config_path=runtime, output_dir=tmp_path / "mock", job_id="1", options=options) == 0
        assert time.monotonic() - started < 60

    def test_a_mock_does_not_wait_for_exporters_nothing_runs(self, host, tmp_path):
        runtime = self._submit(host, tmp_path)
        assert load_config(runtime).telemetry.startup_timeout_seconds == 180
        options = MockOptions(child_duration_s=0.0, phase_pause_s=0.0)
        with patch("srtctl.core.power.session.PowerTelemetrySession._wait_for_readiness") as wait:
            run_mock_sweep(config_path=runtime, output_dir=tmp_path / "mock", job_id="1", options=options)
        wait.assert_not_called()

    def test_a_render_with_preflight_off_writes_its_launch_plan(self, host, tmp_path):
        host.configure({"default_gpu_exporter": dict(self.IMAGE_ON_THE_NODES)})
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe(model=self._files(tmp_path))))
        _apply(submit.submit_single, config_path=path, render_dir=tmp_path / "render", preflight_on=False)
        assert (tmp_path / "render" / "launch_plan.yaml").exists()


class TestRuntimeConfigText:
    """What the rewrite of the recipe keeps."""

    def _text(self, host, tmp_path, recipe_text, cluster=None) -> str | None:
        host.configure(cluster or {})
        path = tmp_path / "recipe.yaml"
        path.write_text(recipe_text)
        return prepare_power_default(
            recipe_text, load_config(path), preflight=False, cluster_config=load_cluster_config()
        )[2]

    def test_an_older_lockfile_keeps_the_block_when_it_is_locked_again(self, host, tmp_path):
        """It has a lock: section and no telemetry: key; stripping the lock must not take the new block."""
        recipe = yaml.safe_dump(_recipe(), sort_keys=False)
        text = self._text(host, tmp_path, f"{recipe}{_LOCK_COMMENT}lock:\n  version: 1\n")
        assert yaml.safe_load(text)["lock"] == {"version": 1}
        assert text.count("Lock section") == 1 and text.index("telemetry:") < text.index("Lock section")
        relocked = yaml.safe_load(_strip_lock_section(text))
        assert relocked["telemetry"]["origin"] == "default" and "lock" not in relocked

    def test_a_string_yaml_reads_as_a_boolean_stays_a_string(self, host, tmp_path):
        text = self._text(host, tmp_path, yaml.safe_dump(_recipe(telemetry={"storage_subdir": "off"})))
        assert yaml.safe_load(text)["telemetry"]["storage_subdir"] == "off"

    def test_a_comment_after_the_telemetry_block_is_kept(self, host, tmp_path):
        recipe = yaml.safe_dump(_recipe(), sort_keys=False)
        text = self._text(
            host, tmp_path, f"telemetry:\n  collect_interval_ms: 500  # mine\n\n# The deployment.\n{recipe}"
        )
        assert "# mine" in text and "# The deployment.\nschema: 2" in text
        assert yaml.safe_load(text)["telemetry"]["collect_interval_ms"] == 500

    def test_a_duplicate_key_is_no_new_error_with_the_default_off(self, host, tmp_path):
        text = yaml.safe_dump(_recipe()) + "name: again\n"
        assert self._text(host, tmp_path, text, {"default_telemetry": False}) is None


class TestRenderKeepsTheUsersFiles:
    def _render(self, host, tmp_path, config_path=None):
        host.configure({})
        path = config_path or tmp_path / "recipe.yaml"
        if config_path is None:
            path.write_text(yaml.safe_dump(_recipe()))
        _apply(submit.submit_single, config_path=path, render_dir=tmp_path / "render")

    def test_an_unmarked_file_at_the_runtime_config_name_fails_the_render(self, host, tmp_path):
        mine = tmp_path / "render" / "config_resolved.yaml"
        mine.parent.mkdir()
        mine.write_text("mine: true\n")
        with pytest.raises(SrtFailure, match="config_resolved.yaml.*was not written by srtctl"):
            self._render(host, tmp_path)
        assert mine.read_text() == "mine: true\n"
        assert [entry.name for entry in mine.parent.iterdir()] == ["config_resolved.yaml"]

    def test_the_source_recipe_is_not_overwritten(self, host, tmp_path):
        self._render(host, tmp_path)
        source = tmp_path / "render" / "config_resolved.yaml"
        before = source.read_text()
        with pytest.raises(SrtFailure, match="is the recipe being rendered"):
            self._render(host, tmp_path, config_path=source)
        assert source.read_text() == before

    def test_an_earlier_render_is_replaced(self, host, tmp_path):
        self._render(host, tmp_path)
        self._render(host, tmp_path)
