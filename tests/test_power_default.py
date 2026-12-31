# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The power telemetry default: CPU, GPU and NVSwitch power on by default, by GPU type, from a table.

``resolve_config_with_defaults`` (core/config.py) looks the recipe's GPU type up in the table
(core/telemetry_defaults.py, configs/telemetry-defaults.yaml) and, for a block that names no power
component, fills the row in, marked ``origin: default``, after loading the recipe as written. The row
is the base, the recipe's values win, and srtslurm.yaml has the last word on the row's exporters.
Loading judges the merged block from the config alone (``SrtConfig._apply_telemetry_default_gate``)
and ``decide_power_default`` (core/power_default.py) adds the submit host's checks: what the
submitter can fix fails, naming the fix; GPU power alone is dropped with a warning where the recipe
or cluster cannot support it. Setup, preflight and the launch read that decision.
tests/test_power_default_persist.py covers how submit writes it into the job's runtime config.
"""

import copy
import dataclasses
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from marshmallow import ValidationError

import srtctl.core.config as core_config
from srtctl.cli.mixins.telemetry_stage import dcgm_exporter_command_template, resolve_exporter_command
from srtctl.contract.failures import SrtFailure
from srtctl.core import power_default as power_default_module
from srtctl.core import setup_checks, telemetry_defaults
from srtctl.core.config import (
    cluster_config_from_raw,
    cluster_wrote,
    generate_override_configs,
    resolve_config_with_defaults,
)
from srtctl.core.power_default import decide_power_default
from srtctl.core.schema import (
    DEFAULT_DCGM_EXPORTER,
    ClusterConfig,
    CpuPowerConfig,
    SrtConfig,
    power_telemetry_runs,
)
from srtctl.core.telemetry_defaults import TABLE_RELATIVE_PATH, TelemetryDefaultsError, table_path
from srtctl.core.validation import preflight_config_variants
from srtctl.services.implicit import DCGM_EXPORTER_SERVICE_NAME, effective_services

SKIP_WARNING = "Power telemetry default skipped"
GPU_SKIP_WARNING = "Power telemetry default: GPU power skipped"
# Starts every error for a default-filled block that cannot run for a reason the submitter can fix.
DEFAULT_ERROR = "power telemetry default cannot run"

REPO_TABLE = Path(__file__).resolve().parents[1] / TABLE_RELATIVE_PATH
NVSWITCH_EXPORTER = {"container_image": "nvcr.io#nvidia/k8s/dcgm-exporter:4.5.2-4.8.1-distroless", "port": 9402}
# The exporter image the shipped row names for both the GPU and the NVSwitch leg.
ROW_IMAGE = "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless"
CLUSTER_GPU_EXPORTER = {"container_image": "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless", "port": 19401}
# The telemetry block of the shipped `nvidia` row; `nvidia-pcie` is this without nvswitch_exporter.
SHIPPED_BLOCK = {
    "storage_subdir": "power",
    "startup_timeout_seconds": 180,
    "dcgm_exporter": {"container_image": ROW_IMAGE, "port": 9401},
    "nvswitch_exporter": {"container_image": ROW_IMAGE, "port": 9403},
    "cpu_power_exporter": {"port": 9405, "source": "auto"},
}

# The two blocks InferenceX merges into every recipe that measures power
# (inferencex-e2e/configs/srt-recipes/telemetry-dcgm.yaml and telemetry-native.yaml).
INFERENCEX_DCGM_BLOCK = {
    "enabled": True,
    "collect_interval_ms": 1000,
    "storage_subdir": "power",
    "startup_timeout_seconds": 120,
    "request_timeout_seconds": 2,
    "required": False,
    "dcgm_exporter": {
        "container_image": "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless",
        "port": 19401,
        "command": "dcgm-exporter --collect-interval=1000 --address :19401 -f /configs/dcgm-counters-noprof.csv",
    },
}
INFERENCEX_NATIVE_BLOCK = {"enabled": True, "storage_subdir": "power", "startup_timeout_seconds": 300, "required": True}


def _checkout(root: Path, *, cpu_power_exporter: bool) -> Path:
    """A srtctl checkout after make setup, with or without the optional CPU power exporter."""
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "nats-server").touch()
    (root / "configs" / "etcd").touch()
    (root / "bin").mkdir()
    (root / "bin" / "uv").touch()
    (root / "bin" / "tachometer-scraper").touch()
    if cpu_power_exporter:
        exporter = root / "bin" / "cpu-power-exporter"
        exporter.write_text("#!/bin/sh\n")  # not an ELF, so no architecture is claimed
        exporter.chmod(0o755)
    return root


@pytest.fixture
def srtslurm(monkeypatch, tmp_path):
    """Set the srtslurm.yaml settings srtctl reads at submit (srtctl_root, port_bases).

    By default the checkout has bin/cpu-power-exporter installed; tests of a checkout
    without it call ``srtslurm(srtctl_root=<tree without it>)``.
    """
    settings = {"srtctl_root": str(_checkout(tmp_path / "srtctl", cpu_power_exporter=True))}

    def configure(**overrides):
        settings.update(overrides)

    monkeypatch.setattr(core_config, "get_srtslurm_setting", lambda key, default=None: settings.get(key, default))
    return configure


@pytest.fixture(autouse=True)
def _installed_checkout(srtslurm):
    """Every test loads against a checkout with the exporter installed unless it says otherwise."""


def _cluster(**settings):
    """A cluster config as load_cluster_config returns it for an srtslurm.yaml holding ``settings``.

    Loaded and dumped back through ClusterConfig, with the keys the file wrote recorded: a key left
    out here was not written (the default table's exporters apply), one set to None is a written null.
    The table is this repo's configs/telemetry-defaults.yaml unless ``default_telemetry`` says otherwise.
    """
    return cluster_config_from_raw(settings)


def _recipe(gpu_type="gb300", telemetry=None, benchmark=None, **extra):
    recipe = {
        "schema": 2,
        "name": "test",
        "model": {"path": "/model", "container": "/image", "precision": "bf16"},
        "resources": {"gpu_type": gpu_type} if gpu_type else {},
        "roles": {"agg": {"nodes": 1}},
        "benchmark": benchmark or {"type": "sa-bench", "isl": 1024, "osl": 1024, "concurrencies": [8]},
        **extra,
    }
    if telemetry is not None:
        recipe["telemetry"] = telemetry
    return recipe


def _load(recipe, cluster, *, preflight=True):
    """Load the recipe and decide its power default, as ``srtctl apply`` does."""
    loaded = SrtConfig.Schema().load(resolve_config_with_defaults(recipe, cluster))
    return decide_power_default(loaded, preflight=preflight)[0]


def _srtslurm_yaml(tmp_path, monkeypatch, text):
    """The cluster config ``load_cluster_config`` reads from a real srtslurm.yaml holding ``text``."""
    path = tmp_path / "srtslurm.yaml"
    path.write_text(text)
    monkeypatch.setenv("SRTSLURM_CONFIG", str(path))
    cluster = core_config.load_cluster_config()
    assert cluster is not None, "srtslurm.yaml did not load"
    return cluster


def _exporter(exporter):
    return None if exporter is None else (exporter.container_image, exporter.port)


def _table(tmp_path, text, name="telemetry-defaults.yaml"):
    path = tmp_path / name
    path.write_text(text)
    return path


class TestDetection:
    @pytest.mark.parametrize(
        "gpu_type", ["gb300", "gb200", "b200", "b300", "h100", "h200", "vr200", "GB300", " h100 ", "VR200"]
    )
    def test_a_gpu_type_in_the_shipped_table_gets_its_row(self, gpu_type):
        resolved = resolve_config_with_defaults(_recipe(gpu_type), _cluster())
        assert resolved["telemetry"] == {
            "storage_subdir": "power",
            "startup_timeout_seconds": 180,
            "dcgm_exporter": {"container_image": ROW_IMAGE, "port": 9401},
            "nvswitch_exporter": {"container_image": ROW_IMAGE, "port": 9403},
            "cpu_power_exporter": {"port": 9405, "source": "auto"},
            "enabled": True,
            "origin": "default",
        }
        telemetry = decide_power_default(SrtConfig.Schema().load(resolved), preflight=True)[0].telemetry
        assert telemetry.enabled and telemetry.from_default
        assert (telemetry.cpu_power_exporter.port, telemetry.cpu_power_exporter.source) == (9405, "auto")
        assert (telemetry.collect_interval_ms, telemetry.startup_timeout_seconds) == (1000, 180.0)
        assert (telemetry.storage_subdir, telemetry.required) == ("power", False)

    def test_the_cluster_default_gpu_type_counts_when_the_recipe_sets_none(self):
        telemetry = _load(_recipe(gpu_type=None), _cluster(default_gpu_type=" GB200 ")).telemetry
        assert telemetry.enabled and telemetry.from_default

    def test_the_recipe_gpu_type_wins_over_the_cluster_one(self):
        telemetry = _load(_recipe("mi355x"), _cluster(default_gpu_type="gb200")).telemetry
        assert not telemetry.enabled and telemetry.origin is None

    @pytest.mark.parametrize("gpu_type", ["mi355x", "mi300x", "not-a-gpu", "nvidia-h100", None])
    def test_a_gpu_type_in_no_row_or_unset_gets_nothing(self, gpu_type, caplog):
        with caplog.at_level(logging.INFO, logger="srtctl.core.config"):
            resolved = resolve_config_with_defaults(_recipe(gpu_type), _cluster())
        assert "telemetry" not in resolved
        assert not _load(_recipe(gpu_type), _cluster()).telemetry.enabled
        assert ("is in no row of" if gpu_type else "no gpu_type") in caplog.text
        assert str(REPO_TABLE) in caplog.text

    def test_no_srtslurm_yaml_means_no_default(self):
        assert "telemetry" not in resolve_config_with_defaults(_recipe("gb300"), None)

    def test_a_gpu_type_inside_variants_base_is_found_after_expansion(self):
        base = _recipe("gb300")
        del base["schema"]  # declared beside `base`, not inside it
        raw = {
            "schema": 2,
            "base": base,
            "override_c16": {"benchmark": {"concurrencies": [16]}},
            "override_c32": {"benchmark": {"concurrencies": [32]}},
        }
        variants = generate_override_configs(raw)
        assert [suffix for suffix, _ in variants] == ["c16", "c32"]
        for _suffix, variant in variants:
            telemetry = _load(variant, _cluster()).telemetry
            assert telemetry.enabled and telemetry.from_default


class TestTable:
    """The table is data: a cluster table replaces the shipped one, and a broken one fails the submit."""

    def test_the_shipped_table_loads(self):
        rows = core_config.load_telemetry_table(REPO_TABLE)
        assert rows and all(row.gpu_types for row in rows)

    @pytest.mark.parametrize("setting", ["off", "OFF", False])
    def test_off_turns_the_default_off(self, setting, tmp_path):
        # A bare `off` in srtslurm.yaml reaches srtctl as false.
        cluster_yaml = yaml.safe_load(f"default_telemetry: {'off' if setting is False else setting}")
        cluster = _cluster(**cluster_yaml)
        assert "telemetry" not in resolve_config_with_defaults(_recipe("gb300"), cluster)

    def test_a_cluster_table_replaces_the_shipped_one(self, tmp_path):
        table = _table(
            tmp_path,
            "- name: site\n  gpu_types: [mi355x]\n  telemetry:\n    cpu_power_exporter: {port: 9410, source: rapl}\n",
        )
        cluster = _cluster(default_telemetry=str(table))
        assert "telemetry" not in resolve_config_with_defaults(_recipe("gb300"), cluster)
        telemetry = _load(_recipe("mi355x"), cluster).telemetry
        assert telemetry.from_default
        assert (telemetry.cpu_power_exporter.port, telemetry.cpu_power_exporter.source) == (9410, "rapl")
        # No startup_timeout_seconds in this row: nothing of the shipped row leaks in.
        assert telemetry.startup_timeout_seconds == 30.0

    def test_a_relative_table_path_is_read_next_to_the_srtslurm_yaml_that_was_loaded(self, tmp_path, monkeypatch):
        """The loader records the file it read, so nothing looks srtslurm.yaml up a second time."""
        site = tmp_path / "site"
        site.mkdir()
        _table(
            site,
            "- name: site\n  gpu_types: [gb300]\n  telemetry: {startup_timeout_seconds: 240}\n",
            "site-table.yaml",
        )
        cluster = _srtslurm_yaml(site, monkeypatch, "default_telemetry: site-table.yaml\n")
        assert cluster.source_path == site / "srtslurm.yaml"
        # Neither the environment nor the working directory leads back to the file any more.
        monkeypatch.delenv("SRTSLURM_CONFIG")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        assert telemetry_defaults.table_path(cluster) == site / "site-table.yaml"
        telemetry = _load(_recipe("gb300"), cluster).telemetry
        assert telemetry.startup_timeout_seconds == 240

    def test_a_relative_table_path_in_a_hand_built_mapping_is_read_from_the_working_directory(
        self, tmp_path, monkeypatch
    ):
        """A mapping that was not loaded from a file has no directory of its own: the path is as written."""
        site = tmp_path / "site"
        site.mkdir()
        (site / "srtslurm.yaml").write_text("default_telemetry: site-table.yaml\n")
        _table(
            site, "- name: site\n  gpu_types: [gb300]\n  telemetry: {startup_timeout_seconds: 240}\n", "site-table.yaml"
        )
        monkeypatch.setenv("SRTSLURM_CONFIG", str(site / "srtslurm.yaml"))
        here = tmp_path / "here"
        here.mkdir()
        _table(
            here, "- name: here\n  gpu_types: [gb300]\n  telemetry: {startup_timeout_seconds: 300}\n", "site-table.yaml"
        )
        monkeypatch.chdir(here)
        for cluster in ({"default_telemetry": "site-table.yaml"}, _cluster(default_telemetry="site-table.yaml")):
            assert telemetry_defaults.table_path(cluster) == here / "site-table.yaml"
            assert _load(_recipe("gb300"), cluster).telemetry.startup_timeout_seconds == 300

    def test_a_copied_cluster_config_keeps_the_file_it_was_loaded_from(self, tmp_path, monkeypatch):
        cluster = _srtslurm_yaml(tmp_path, monkeypatch, "default_gpu_type: gb300\n")
        copied = copy.deepcopy(cluster)
        assert copied.source_path == tmp_path / "srtslurm.yaml"
        assert copied.written_keys == frozenset({"default_gpu_type"})

    def test_a_checkout_without_the_table_gets_no_default_and_a_warning_with_the_fix(self, tmp_path, caplog):
        """A table missing where srtctl looked by itself is easy to miss: say where, and how to get one."""
        cluster = _cluster(srtctl_root=str(tmp_path / "old-checkout"))
        with caplog.at_level(logging.DEBUG, logger="srtctl.core.config"):
            assert "telemetry" not in resolve_config_with_defaults(_recipe("gb300"), cluster)
        (record,) = [r for r in caplog.records if "Power telemetry default off" in r.getMessage()]
        message = record.getMessage()
        assert record.levelno == logging.WARNING
        assert f"no power telemetry default table at {tmp_path / 'old-checkout' / TABLE_RELATIVE_PATH}" in message
        for fix in ("srtctl_root", "default_telemetry: <path>", "default_telemetry: off"):
            assert fix in message
        # The fixes come before the opt-out.
        assert message.index("srtctl_root") < message.index("default_telemetry: off")

    @pytest.mark.parametrize("setting", ["off", False])
    def test_a_missing_table_is_not_warned_about_when_the_default_is_off(self, setting, tmp_path, caplog):
        cluster = _cluster(srtctl_root=str(tmp_path / "old-checkout"), default_telemetry=setting)
        with caplog.at_level(logging.DEBUG, logger="srtctl.core.config"):
            assert "telemetry" not in resolve_config_with_defaults(_recipe("gb300"), cluster)
        (record,) = [r for r in caplog.records if "Power telemetry default off" in r.getMessage()]
        assert record.levelno == logging.DEBUG
        assert "default_telemetry: off" in record.getMessage()

    def test_a_recipe_with_its_own_power_choice_is_not_warned_about_a_missing_table(self, tmp_path, caplog):
        cluster = _cluster(srtctl_root=str(tmp_path / "old-checkout"))
        with caplog.at_level(logging.DEBUG, logger="srtctl.core.config"):
            resolve_config_with_defaults(_recipe("gb300", telemetry={"enabled": False}), cluster)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_a_gpu_type_in_no_row_stays_an_info_line(self, caplog):
        with caplog.at_level(logging.DEBUG, logger="srtctl.core.config"):
            resolve_config_with_defaults(_recipe("mi355x"), _cluster())
        (record,) = [r for r in caplog.records if "Power telemetry default off" in r.getMessage()]
        assert record.levelno == logging.INFO

    @pytest.mark.parametrize("setting", ["missing/site-table.yaml", "disabled", "none"])
    def test_a_named_table_that_does_not_exist_fails_naming_the_path(self, setting, tmp_path, monkeypatch):
        """Only the unset key falls back to "no default"; a path the cluster wrote must exist."""
        cluster = _srtslurm_yaml(tmp_path, monkeypatch, f"default_telemetry: {setting}\n")
        with pytest.raises(TelemetryDefaultsError) as raised:
            resolve_config_with_defaults(_recipe("gb300"), cluster)
        assert str(tmp_path / setting) in str(raised.value) and "does not exist" in str(raised.value)
        # A recipe that makes its own power choice never asks for the table.
        resolve_config_with_defaults(_recipe("gb300", telemetry={"enabled": False}), cluster)

    def test_the_table_comes_from_the_srtctl_root_checkout(self, tmp_path):
        root = tmp_path / "checkout"
        (root / "configs").mkdir(parents=True)
        (root / TABLE_RELATIVE_PATH).write_text("- name: x\n  gpu_types: [h100]\n  telemetry: {}\n")
        cluster = _cluster(srtctl_root=str(root))
        assert "telemetry" not in resolve_config_with_defaults(_recipe("gb300"), cluster)
        assert resolve_config_with_defaults(_recipe("h100"), cluster)["telemetry"]["origin"] == "default"

    @pytest.mark.parametrize(
        ("text", "problem"),
        [
            ("- name: a\n  gpu_types: [h100\n", "is not valid YAML"),
            ("name: a\n", "must be a list of rows"),
            (
                "- name: a\n  gpu_types: [h100]\n  telemetry: {}\n- name: b\n  gpu_types: [' H100']\n  telemetry: {}\n",
                "gpu_type 'h100' is in row 'a' and row 'b'",
            ),
            ("- name: a\n  gpu_types: [h100]\n  telemetry: {cpu_power_exporterr: {}}\n", "not a valid telemetry block"),
            (
                "- name: a\n  gpu_types: [h100]\n  telemetry: {collect_interval_ms: soon}\n",
                "not a valid telemetry block",
            ),
            ("- name: a\n  gpu_types: [h100]\n  telemetry: {enabled: false}\n", "must not set enabled"),
            ("- name: a\n  gpu_types: [h100]\n  telemetry: {origin: default}\n", "must not set origin"),
            ("- name: a\n  gpus: [h100]\n  telemetry: {}\n", "unknown keys gpus; missing keys gpu_types"),
            ("- name: a\n  gpu_types: []\n  telemetry: {}\n", "gpu_types must be a non-empty list"),
            ("- name: a\n  gpu_types: [h100]\n  telemetry: []\n", "telemetry must be a mapping"),
            (
                "- name: a\n  gpu_types: [h100]\n  telemetry:\n    cpu_power: {enabled: true, sample_interval_seconds: 0}\n",
                "row 'a': telemetry.cpu_power.sample_interval_seconds must be finite and positive",
            ),
            (
                "- name: a\n  gpu_types: [h100]\n  telemetry:\n    cpu_power: {required: true}\n",
                "row 'a': telemetry.cpu_power.required has no effect unless telemetry.cpu_power.enabled",
            ),
            (
                "- name: a\n  gpu_types: [h100]\n  telemetry:\n    cpu_power: {enabled: true, storage_subdir: power}\n",
                "row 'a': telemetry.cpu_power.storage_subdir must differ from telemetry.storage_subdir",
            ),
            (
                "- name: a\n  gpu_types: [h100]\n  telemetry:\n    cpu_power: {enabled: true, storage_subdir: cpu_watts}\n",
                "row 'a': telemetry.cpu_power.storage_subdir 'cpu_watts' must be named cpu or cpu_power",
            ),
            (
                "- name: a\n  gpu_types: [h100]\n  telemetry:\n    cpu_power: {storage_subdir: node}\n",
                "row 'a': telemetry.cpu_power.storage_subdir 'node' must be named cpu or cpu_power",
            ),
            (
                "- name: a\n  gpu_types: [gb300, ' GB300']\n  telemetry: {}\n",
                "row 'a': gpu_types lists 'gb300' more than once",
            ),
            (
                "- name: a\n  gpu_types: [h100]\n  telemetry: {}\n- name: a\n  gpu_types: [h200]\n  telemetry: {}\n",
                "row 2: name 'a' is already used by row 1",
            ),
        ],
        ids=[
            "bad-yaml",
            "not-a-list",
            "duplicate-gpu-type",
            "unknown-key",
            "bad-value",
            "enabled",
            "origin",
            "row-keys",
            "empty-gpu-types",
            "telemetry-not-mapping",
            "cpu_power-bad-interval",
            "cpu_power-required-not-enabled",
            "cpu_power-shared-subdir",
            "cpu_power-subdir-the-report-reads-as-gpu",
            "cpu_power-subdir-the-report-reads-as-gpu-not-enabled",
            "gpu-type-twice-in-a-row",
            "duplicate-row-name",
        ],
    )
    def test_a_malformed_table_fails_naming_the_file(self, text, problem, tmp_path):
        table = _table(tmp_path, text)
        with pytest.raises(TelemetryDefaultsError) as raised:
            resolve_config_with_defaults(_recipe("gb300"), _cluster(default_telemetry=str(table)))
        assert str(table) in str(raised.value) and problem in str(raised.value)
        assert raised.value.code.value == "setup_incomplete"

    @pytest.mark.parametrize("subdir", ["cpu", "cpu_power"])
    def test_a_row_cpu_power_directory_the_energy_report_reads_as_cpu_loads(self, subdir, tmp_path):
        row = f"- name: a\n  gpu_types: [gb300]\n  telemetry:\n    cpu_power: {{enabled: true, storage_subdir: {subdir}}}\n"
        cluster = _cluster(default_telemetry=str(_table(tmp_path, row)))
        assert _load(_recipe("gb300"), cluster).telemetry.cpu_power.storage_subdir == subdir

    def test_a_table_that_is_not_utf8_fails_naming_the_file(self, tmp_path):
        table = tmp_path / "telemetry-defaults.yaml"
        table.write_bytes("- name: caf\xe9\n  gpu_types: [h100]\n  telemetry: {}\n".encode("latin-1"))
        with pytest.raises(TelemetryDefaultsError) as raised:
            resolve_config_with_defaults(_recipe("gb300"), _cluster(default_telemetry=str(table)))
        assert str(table) in str(raised.value) and "is not UTF-8 text" in str(raised.value)

    def test_a_recipe_that_makes_its_own_choice_never_reads_the_table(self, tmp_path):
        table = _table(tmp_path, "not: [a, list\n")
        cluster = _cluster(default_telemetry=str(table))
        for block in ({"enabled": False}, {"enabled": True, "cpu_power_exporter": {"port": 9405}}):
            resolve_config_with_defaults(_recipe("gb300", telemetry=block), cluster)

    def test_an_edited_table_is_read_again(self, tmp_path):
        table = _table(tmp_path, "- name: a\n  gpu_types: [h100]\n  telemetry: {startup_timeout_seconds: 60}\n")
        cluster = _cluster(default_telemetry=str(table))
        assert _load(_recipe("h100"), cluster).telemetry.startup_timeout_seconds == 60
        table.write_text("- name: a\n  gpu_types: [h100]\n  telemetry: {startup_timeout_seconds: 90.0}\n")
        assert _load(_recipe("h100"), cluster).telemetry.startup_timeout_seconds == 90


class TestRecipeTelemetryWins:
    @pytest.mark.parametrize(
        "block",
        [
            {"enabled": False},
            {"enabled": False, "collect_interval_ms": 500},
            {"enabled": True, "dcgm_exporter": None, "cpu_power_exporter": {"port": 9405}},
            {"cpu_power_exporter": None},
            {"cpu_power": {"enabled": False}},
            {"enabled": True, "nvswitch_exporter": None},
            INFERENCEX_DCGM_BLOCK,
        ],
        ids=[
            "enabled-false",
            "enabled-false-tuning",
            "cpu-only",
            "cpu-null",
            "cpu_power",
            "nvswitch-null",
            "inferencex-dcgm",
        ],
    )
    def test_a_block_that_names_a_power_component_is_left_as_written(self, block):
        recipe = _recipe("gb300", telemetry=copy.deepcopy(block))
        resolved = resolve_config_with_defaults(recipe, _cluster(default_gpu_exporter=None))
        assert resolved["telemetry"] == block

    @pytest.mark.parametrize("value", ["false", "no", "off", "False", "0", 0, "true", "yes", 1])
    def test_enabled_is_read_as_the_schema_reads_it(self, value):
        """A quoted 'false' / 'no' / 'off' is off on main; it must not be taken for "no choice"."""
        block = {"enabled": value}
        off = _load(_recipe("gb300", telemetry=dict(block)), _cluster(default_telemetry=False)).telemetry.enabled
        resolved = resolve_config_with_defaults(_recipe("gb300", telemetry=dict(block)), _cluster())
        telemetry = _load(_recipe("gb300", telemetry=dict(block)), _cluster()).telemetry
        if off:
            assert resolved["telemetry"]["origin"] == "default" and telemetry.from_default
        else:
            assert "origin" not in resolved["telemetry"] and "cpu_power_exporter" not in resolved["telemetry"]
            assert not telemetry.enabled and telemetry.origin is None

    def test_an_honored_block_loads_with_the_schema_defaults(self):
        """A component key keeps the block as main loads it: 30 s startup, no CPU leg added."""
        block = {
            "enabled": True,
            "dcgm_exporter": {"container_image": "nvcr.io#nvidia/k8s/dcgm-exporter:x", "port": 9401},
        }
        telemetry = _load(_recipe("gb300", telemetry=block), _cluster()).telemetry
        assert telemetry.origin is None
        assert telemetry.cpu_power_exporter is None
        assert telemetry.startup_timeout_seconds == 30.0

    @pytest.mark.parametrize(
        "block",
        [{"enabled": True}, {"enabled": True, "startup_timeout_seconds": 300}, INFERENCEX_NATIVE_BLOCK],
        ids=["enabled-true", "enabled-true-tuning", "inferencex-native"],
    )
    def test_enabled_true_with_no_component_takes_the_default(self, block):
        """Hecate job 1688295: a bare `enabled: true` used to get GPU power but no CPU power."""
        telemetry = _load(_recipe("gb300", telemetry=copy.deepcopy(block)), _cluster()).telemetry
        assert telemetry.from_default
        assert telemetry.dcgm_exporter is not None
        assert telemetry.cpu_power_exporter.port == 9405
        assert telemetry.startup_timeout_seconds == block.get("startup_timeout_seconds", 180.0)

    @pytest.mark.parametrize("gpu_type", ["mi355x", None])
    def test_enabled_true_where_the_default_does_not_apply_is_unchanged(self, gpu_type):
        telemetry = _load(_recipe(gpu_type, telemetry={"enabled": True}), _cluster()).telemetry
        assert telemetry.origin is None
        assert telemetry.enabled and telemetry.dcgm_exporter is not None
        assert telemetry.cpu_power_exporter is None

    def test_a_tuning_only_block_is_filled_and_keeps_its_values(self):
        # The 16 InferenceX kimik3.1/vllm AgentX recipes carry exactly this block.
        telemetry = _load(_recipe("gb300", telemetry={"collector_join_timeout_seconds": 12}), _cluster()).telemetry
        assert telemetry.enabled and telemetry.from_default
        assert telemetry.collector_join_timeout_seconds == 12
        assert telemetry.cpu_power_exporter.port == 9405

    def test_recipe_tuning_values_beat_the_row(self):
        block = {"startup_timeout_seconds": 300, "storage_subdir": "watts", "required": True}
        telemetry = _load(_recipe("gb300", telemetry=block), _cluster()).telemetry
        assert (telemetry.startup_timeout_seconds, telemetry.storage_subdir, telemetry.required) == (300, "watts", True)

    @pytest.mark.parametrize(
        ("block", "key"),
        [
            ({"collector_join_timeout_seconds": 5}, "collector_join_timeout_seconds"),
            ({"collect_interval_ms": 0}, "collect_interval_ms must be positive"),
            ({"collect_interval_ms": 60000}, "collect_interval_ms=60000"),
            ({"startup_timeout_seconds": -1}, "startup_timeout_seconds"),
            ({"request_timeout_seconds": 0}, "request_timeout_seconds"),
            ({"storage_subdir": "../out"}, "storage_subdir"),
        ],
        ids=["join-timeout", "interval-0", "interval", "startup-timeout", "request-timeout", "storage-subdir"],
    )
    def test_a_bad_tuning_value_in_a_tuning_only_block_fails_naming_the_fix(self, block, key):
        """The row is the base and the recipe's values win; a merged block that does not validate fails."""
        recipe = _recipe("gb300", telemetry=copy.deepcopy(block))
        # Main never validated these with telemetry off, so the recipe loads without the default.
        assert not _load(copy.deepcopy(recipe), _cluster(default_telemetry=False)).telemetry.enabled
        with pytest.raises(ValidationError) as raised:
            _load(recipe, _cluster())
        message = str(raised.value)
        assert DEFAULT_ERROR in message and key in message
        assert "in the recipe's telemetry block" in message
        # Fix first; telemetry off is the last resort, with its cost stated.
        assert "To keep power telemetry, apply the fix above." in message
        assert (
            "Only if this run must use this configuration as is, set telemetry.enabled: false in the recipe; "
            "the run will then collect no power data." in message
        )
        assert "to submit without it" not in message


class TestRecipeAsWrittenFirst:
    """The recipe is loaded as written before the default is filled: its own errors stay main's."""

    @pytest.mark.parametrize(
        ("block", "message"),
        [
            ({"enabled": True, "collect_interval_ms": 0}, "collect_interval_ms must be positive"),
            ({"enabled": True, "collector_join_timeout_seconds": 5}, "collector_join_timeout_seconds"),
            ({"enabled": True, "storage_subdir": "../out"}, "storage_subdir"),
        ],
        ids=["interval", "join-timeout", "storage-subdir"],
    )
    def test_enabled_true_with_a_bad_tuning_value_fails_as_on_main(self, block, message):
        with pytest.raises(ValidationError, match=message):
            _load(_recipe("gb300", telemetry=block), _cluster())
        with pytest.raises(ValidationError, match=message):
            _load(_recipe("gb300", telemetry=block), _cluster(default_telemetry=False))

    def test_enabled_true_with_a_tachometer_storage_clash_fails_as_on_main(self):
        recipe = _recipe(
            "gb300", telemetry={"enabled": True}, observability={"tachometer": {"storage_subdir": "power"}}
        )
        with pytest.raises(ValidationError, match="storage_subdir must be different"):
            _load(recipe, _cluster())

    def test_a_colocated_recipe_that_does_not_fit_keeps_its_own_error(self):
        """Review finding: the default's port check packed the workers first and raised IndexError."""
        recipe = {
            "schema": 2,
            "name": "roles-test",
            "model": {"path": "/m", "container": "/c.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "engine": "sglang",
            "roles": {
                "prefill": {"nodes": 1, "workers": 1, "gpus": 6, "args": {"tensor-parallel-size": 6}},
                "decode": {"nodes": "colocate", "workers": 1, "gpus": 4, "args": {"tensor-parallel-size": 4}},
            },
            "frontend": {"type": "dynamo"},
            "benchmark": {"type": "sa-bench", "isl": 128, "osl": 128, "concurrencies": "4"},
        }
        with pytest.raises(ValidationError, match="colocated decode workers do not fit on the prefill nodes"):
            _load(recipe, _cluster())

    def test_a_recipe_that_fails_as_written_gets_no_default(self):
        recipe = _recipe("gb300", benchmark={"type": "sa-bench", "isl": 1024, "osl": 1024, "concurrencies": [8]})
        recipe["roles"] = {"agg": {"nodes": 0}}
        resolved = resolve_config_with_defaults(recipe, _cluster())
        assert "telemetry" not in resolved
        with pytest.raises(ValidationError) as with_default:
            _load(recipe, _cluster())
        with pytest.raises(ValidationError) as without:
            _load(recipe, _cluster(default_telemetry=False))
        assert str(with_default.value) == str(without.value)


class TestShippedRow:
    def test_the_shipped_table_is_two_rows_and_only_nvswitch_differs(self):
        """PCIe-only cards have no NVSwitch, so their row is the other one minus that exporter."""
        without_nvswitch = {key: value for key, value in SHIPPED_BLOCK.items() if key != "nvswitch_exporter"}
        assert yaml.safe_load(REPO_TABLE.read_text()) == [
            {
                "name": "nvidia",
                "gpu_types": ["a100", "h100", "h200", "h20", "b200", "b300", "gb200", "gb300", "vr200", "vrnvl72"],
                "telemetry": SHIPPED_BLOCK,
            },
            {
                "name": "nvidia-pcie",
                "gpu_types": ["l4", "l40s", "rtx5090", "rtx6000pro"],
                "telemetry": without_nvswitch,
            },
        ]

    @pytest.mark.parametrize("gpu_type", ["l4", "l40s", "rtx5090", "rtx6000pro", " L40S "])
    def test_a_pcie_only_gpu_type_gets_gpu_and_cpu_power_and_no_nvswitch(self, gpu_type):
        resolved = resolve_config_with_defaults(_recipe(gpu_type), _cluster())
        assert "nvswitch_exporter" not in resolved["telemetry"]
        config = _load(_recipe(gpu_type), _cluster())
        assert config.telemetry.from_default
        assert config.telemetry_legs() == ["GPU", "CPU"]
        assert _exporter(config.telemetry.dcgm_exporter) == (ROW_IMAGE, 9401)
        assert config.telemetry.nvswitch_exporter is None
        assert config.telemetry.cpu_power_exporter.port == 9405
        assert config.telemetry.startup_timeout_seconds == 180.0

    def test_a_cluster_nvswitch_exporter_still_reaches_a_pcie_only_gpu_type(self):
        """As for a site row that names no exporter: an NVSwitch exporter srtslurm.yaml writes is the cluster's word."""
        config = _load(_recipe("l40s"), _cluster(default_nvswitch_exporter=NVSWITCH_EXPORTER))
        assert _exporter(config.telemetry.nvswitch_exporter) == tuple(NVSWITCH_EXPORTER.values())


class TestClusterExporterStates:
    """srtslurm.yaml default_gpu_exporter / default_nvswitch_exporter: unset, an exporter, or a written null.

    The dumped cluster config cannot tell the three apart (an unset GPU exporter is filled with the
    built-in one, an unset NVSwitch exporter reads None like a null), so these go through
    ``load_cluster_config`` on a real file.
    """

    GPU_YAML = "default_gpu_exporter:\n  container_image: {container_image}\n  port: {port}\n".format(
        **CLUSTER_GPU_EXPORTER
    )
    NVSWITCH_YAML = "default_nvswitch_exporter:\n  container_image: {container_image}\n  port: {port}\n".format(
        **NVSWITCH_EXPORTER
    )
    ROW_GPU = (ROW_IMAGE, 9401)
    ROW_NVSWITCH = (ROW_IMAGE, 9403)

    @pytest.mark.parametrize(
        ("text", "gpu", "nvswitch"),
        [
            ("default_gpu_type: gb300\n", ROW_GPU, ROW_NVSWITCH),
            (GPU_YAML, tuple(CLUSTER_GPU_EXPORTER.values()), ROW_NVSWITCH),
            ("default_gpu_exporter: null\n", None, ROW_NVSWITCH),
            (NVSWITCH_YAML, ROW_GPU, tuple(NVSWITCH_EXPORTER.values())),
            ("default_nvswitch_exporter: null\n", ROW_GPU, None),
            ("default_gpu_exporter: null\ndefault_nvswitch_exporter: null\n", None, None),
            (GPU_YAML + NVSWITCH_YAML, tuple(CLUSTER_GPU_EXPORTER.values()), tuple(NVSWITCH_EXPORTER.values())),
        ],
        ids=["unset", "gpu-set", "gpu-null", "nvswitch-set", "nvswitch-null", "both-null", "both-set"],
    )
    def test_unset_takes_the_row_an_exporter_wins_and_null_turns_the_leg_off(
        self, text, gpu, nvswitch, tmp_path, monkeypatch
    ):
        config = _load(_recipe("gb300"), _srtslurm_yaml(tmp_path, monkeypatch, text))
        telemetry = config.telemetry
        assert telemetry.from_default
        assert (_exporter(telemetry.dcgm_exporter), _exporter(telemetry.nvswitch_exporter)) == (gpu, nvswitch)
        expected_legs = [leg for leg, on in (("GPU", gpu), ("CPU", True), ("NVSwitch", nvswitch)) if on]
        assert config.telemetry_legs() == expected_legs

    def test_the_loaded_cluster_config_holds_cluster_config_fields_only(self, tmp_path, monkeypatch):
        """What records the written keys is not a key: the mapping still loads as a ClusterConfig."""
        cluster = _srtslurm_yaml(tmp_path, monkeypatch, "default_gpu_exporter: null\n")
        schema = ClusterConfig.Schema()
        assert set(cluster) == set(schema.dump(schema.load({})))
        assert schema.dump(schema.load(dict(cluster))) == dict(cluster)
        assert core_config.cluster_wrote(cluster, "default_gpu_exporter")
        assert not core_config.cluster_wrote(cluster, "default_nvswitch_exporter")
        assert not core_config.cluster_wrote(copy.deepcopy(cluster), "default_nvswitch_exporter")

    def test_the_file_record_is_read_by_type_not_by_attribute_name(self, tmp_path):
        """ClusterSettings is checked with isinstance: a plain mapping is read as written, and never probed."""
        from srtctl.core.cluster_settings import ClusterSettings

        loaded = cluster_config_from_raw(
            {"default_gpu_type": "h100", "default_telemetry": "site.yaml"}, source_path=tmp_path / "srtslurm.yaml"
        )
        assert isinstance(loaded, ClusterSettings)
        assert loaded is not None and core_config.ClusterSettings is ClusterSettings
        assert not core_config.cluster_wrote(loaded, "default_gpu_exporter")
        assert telemetry_defaults.table_path(loaded) == tmp_path / "site.yaml"
        plain = dict(loaded)
        assert core_config.cluster_wrote(plain, "default_gpu_exporter")
        assert telemetry_defaults.table_path(plain) == Path.cwd() / "site.yaml"

    def test_the_built_in_exporter_stays_for_the_tachometer(self, tmp_path, monkeypatch):
        cluster = _srtslurm_yaml(tmp_path, monkeypatch, "default_gpu_type: gb300\n")
        resolved = resolve_config_with_defaults(_recipe("gb300"), cluster)
        tachometer = resolved["observability"]["tachometer"]["default_gpu_exporter"]
        assert tachometer["container_image"] == DEFAULT_DCGM_EXPORTER.container_image

    @pytest.mark.parametrize(
        "block",
        [{"enabled": True, "cpu_power_exporter": {"port": 9405}}, {"enabled": True, "cpu_power": {"enabled": True}}],
        ids=["cpu-exporter", "cpu-power"],
    )
    def test_a_recipe_s_own_block_keeps_the_built_in_exporter_and_no_nvswitch(self, block, tmp_path, monkeypatch):
        """As on main: only the default takes the row's exporters."""
        cluster = _srtslurm_yaml(tmp_path, monkeypatch, "default_gpu_type: gb300\n")
        telemetry = _load(_recipe("gb300", telemetry=block), cluster).telemetry
        assert not telemetry.from_default
        assert _exporter(telemetry.dcgm_exporter) == (DEFAULT_DCGM_EXPORTER.container_image, 9401)
        assert telemetry.nvswitch_exporter is None

    def test_a_site_row_without_exporters_inherits_the_built_in_one(self, tmp_path, monkeypatch):
        table = _table(
            tmp_path, "- name: site\n  gpu_types: [gb300]\n  telemetry:\n    cpu_power_exporter: {port: 9405}\n"
        )
        cluster = _srtslurm_yaml(tmp_path, monkeypatch, f"default_telemetry: {table}\n")
        config = _load(_recipe("gb300"), cluster)
        assert _exporter(config.telemetry.dcgm_exporter) == (DEFAULT_DCGM_EXPORTER.container_image, 9401)
        assert config.telemetry_legs() == ["GPU", "CPU"]

    def test_a_site_row_without_exporters_takes_the_cluster_ones(self, tmp_path, monkeypatch):
        table = _table(
            tmp_path, "- name: site\n  gpu_types: [gb300]\n  telemetry:\n    cpu_power_exporter: {port: 9405}\n"
        )
        text = f"default_telemetry: {table}\n{self.GPU_YAML}{self.NVSWITCH_YAML}"
        telemetry = _load(_recipe("gb300"), _srtslurm_yaml(tmp_path, monkeypatch, text)).telemetry
        assert _exporter(telemetry.dcgm_exporter) == tuple(CLUSTER_GPU_EXPORTER.values())
        assert _exporter(telemetry.nvswitch_exporter) == tuple(NVSWITCH_EXPORTER.values())

    def test_a_hand_built_mapping_is_read_as_written(self):
        """No record of the file: the keys the mapping holds are the keys that were set."""
        telemetry = _load(_recipe("gb300"), {"default_gpu_type": "gb300"}).telemetry
        assert (_exporter(telemetry.dcgm_exporter), _exporter(telemetry.nvswitch_exporter)) == (
            self.ROW_GPU,
            self.ROW_NVSWITCH,
        )
        schema = ClusterConfig.Schema()
        dumped = _load(_recipe("gb300"), schema.dump(schema.load({}))).telemetry
        assert _exporter(dumped.dcgm_exporter) == (DEFAULT_DCGM_EXPORTER.container_image, 9401)
        assert dumped.nvswitch_exporter is None


class TestGpuExporter:
    def test_a_cluster_that_sets_no_exporter_gets_the_rows_image(self):
        exporter = _load(_recipe("gb300"), _cluster()).telemetry.dcgm_exporter
        assert (exporter.container_image, exporter.port) == (ROW_IMAGE, 9401)

    def test_a_cluster_exporter_set_in_srtslurm_yaml_is_used(self):
        image = "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless"
        cluster = _cluster(default_gpu_exporter={"container_image": image, "port": 9401})
        assert _load(_recipe("gb300"), cluster).telemetry.dcgm_exporter.container_image == image

    def test_a_null_cluster_exporter_gives_a_cpu_only_run(self):
        telemetry = _load(_recipe("gb300"), _cluster(default_gpu_exporter=None)).telemetry
        assert telemetry.enabled
        assert telemetry.dcgm_exporter is None
        assert telemetry.cpu_power_exporter.port == 9405


class TestNvSwitch:
    """NVSwitch power is a third leg of the default: the row's exporter, the cluster's, or off."""

    def test_a_cluster_nvswitch_exporter_replaces_the_rows(self):
        config = _load(_recipe("gb300"), _cluster(default_nvswitch_exporter=NVSWITCH_EXPORTER))
        assert config.telemetry_legs() == ["GPU", "CPU", "NVSwitch"]
        assert _exporter(config.telemetry.nvswitch_exporter) == tuple(NVSWITCH_EXPORTER.values())

    @pytest.mark.parametrize("gpu_type", ["gb300", "h100", "a100", "b200", "vr200"])
    def test_a_cluster_that_sets_no_nvswitch_exporter_gets_the_rows_on_every_type_of_the_nvidia_row(self, gpu_type):
        config = _load(_recipe(gpu_type), _cluster())
        assert config.telemetry_legs() == ["GPU", "CPU", "NVSwitch"]
        assert _exporter(config.telemetry.nvswitch_exporter) == (ROW_IMAGE, 9403)

    def test_a_null_cluster_nvswitch_exporter_turns_the_leg_off(self):
        assert _load(_recipe("gb300"), _cluster(default_nvswitch_exporter=None)).telemetry_legs() == ["GPU", "CPU"]

    def test_a_port_clash_with_the_cpu_exporter_fails(self):
        cluster = _cluster(default_nvswitch_exporter={**NVSWITCH_EXPORTER, "port": 9405})
        with pytest.raises(ValidationError) as raised:
            _load(_recipe("gb300"), cluster)
        message = str(raised.value)
        assert DEFAULT_ERROR in message
        assert "telemetry.nvswitch_exporter.port=9405 collides with telemetry.cpu_power_exporter.port" in message
        assert "default_nvswitch_exporter" in message

    def test_a_host_native_exporter_without_a_command_fails(self):
        exporter = {"container_image": "", "binary": "/usr/bin/dcgm-exporter", "port": 9402}
        with pytest.raises(ValidationError) as raised:
            _load(_recipe("gb300"), _cluster(default_nvswitch_exporter=exporter))
        message = str(raised.value)
        assert DEFAULT_ERROR in message and "command is required" in message
        assert "default_nvswitch_exporter" in message

    def test_nvswitch_goes_when_neither_gpu_nor_cpu_power_can_run(self, tmp_path, caplog):
        """NVSwitch power never runs alone: with GPU power dropped and no CPU leg the default is off."""
        row = (
            "- name: site\n  gpu_types: [gb300]\n  telemetry:\n"
            "    nvswitch_exporter: {container_image: 'x#dcgm-exporter:1', port: 9403}\n"
        )
        cluster = _cluster(default_telemetry=str(_table(tmp_path, row)))
        with caplog.at_level(logging.WARNING):
            telemetry = _load(_recipe("gb300", benchmark={"type": "sglang-bench"}), cluster).telemetry
        assert not telemetry.enabled and telemetry.nvswitch_exporter is None
        assert GPU_SKIP_WARNING in caplog.text
        assert "neither GPU nor CPU power can run" in caplog.text

    def test_a_recipe_written_block_with_a_bad_cluster_nvswitch_exporter_still_raises(self):
        exporter = {"container_image": "", "binary": "/usr/bin/dcgm-exporter", "port": 9402}
        block = {"enabled": True, "cpu_power_exporter": {"port": 9405}}
        with pytest.raises(ValidationError, match="command is required"):
            _load(_recipe("gb300", telemetry=block), _cluster(default_nvswitch_exporter=exporter))


class TestMergedBlockThatCannotRunFails:
    """The row under the recipe's values must validate: what the submitter can fix fails, naming the fix."""

    def test_a_storage_subdir_shared_with_the_tachometer_fails(self):
        recipe = _recipe("gb300", observability={"tachometer": {"storage_subdir": "power"}})
        assert not _load(copy.deepcopy(recipe), _cluster(default_telemetry=False)).telemetry.enabled
        with pytest.raises(ValidationError) as raised:
            _load(recipe, _cluster())
        message = str(raised.value)
        assert DEFAULT_ERROR in message
        assert "observability.tachometer.storage_subdir and telemetry.storage_subdir must be different" in message
        assert "to another directory" in message

    def test_a_recipe_storage_subdir_that_is_the_rows_cpu_power_directory_fails(self, tmp_path):
        row = "- name: site\n  gpu_types: [gb300]\n  telemetry:\n    cpu_power: {enabled: true}\n"
        cluster = _cluster(default_telemetry=str(_table(tmp_path, row)))
        with pytest.raises(ValidationError) as raised:
            _load(_recipe("gb300", telemetry={"storage_subdir": "cpu_power"}), cluster)
        message = str(raised.value)
        assert DEFAULT_ERROR in message
        assert "telemetry.cpu_power.storage_subdir must differ from telemetry.storage_subdir" in message
        assert "set telemetry.storage_subdir in the recipe to another directory" in message

    def test_a_tachometer_dcgm_exporter_fails(self):
        tachometer = {"dcgm_exporter": {"container_image": "x#dcgm:1", "port": 9401}}
        with pytest.raises(ValidationError) as raised:
            _load(_recipe("gb300", observability={"tachometer": tachometer}), _cluster())
        message = str(raised.value)
        assert DEFAULT_ERROR in message and "shared DCGM exporter" in message
        assert "remove observability.tachometer.dcgm_exporter" in message

    def test_a_tachometer_dcgm_exporter_is_no_problem_once_gpu_power_is_dropped(self, caplog):
        """The clash is with the default's GPU exporter; a recipe GPU power cannot measure has none."""
        tachometer = {"dcgm_exporter": {"container_image": "x#dcgm:1", "port": 9401}}
        recipe = _recipe("gb300", benchmark={"type": "sglang-bench"}, observability={"tachometer": tachometer})
        with caplog.at_level(logging.WARNING):
            assert _load(recipe, _cluster()).telemetry_legs() == ["CPU", "NVSwitch"]
        assert GPU_SKIP_WARNING in caplog.text

    @pytest.mark.parametrize(
        ("exporter", "port", "leg"),
        [
            ("node_exporter", 9405, "telemetry.cpu_power_exporter"),
            ("process_exporter", 9405, "telemetry.cpu_power_exporter"),
            ("node_exporter", 9403, "telemetry.nvswitch_exporter"),
            ("process_exporter", 9403, "telemetry.nvswitch_exporter"),
            ("node_exporter", 9401, "telemetry.dcgm_exporter"),
            ("process_exporter", 9401, "telemetry.dcgm_exporter"),
        ],
        ids=["node-cpu", "process-cpu", "node-nvswitch", "process-nvswitch", "node-gpu", "process-gpu"],
    )
    def test_a_tachometer_exporter_on_a_default_legs_port_fails(self, exporter, port, leg):
        tachometer = {exporter: {"container_image": "x#exporter:1", "port": port}}
        with pytest.raises((ValidationError, SrtFailure)) as raised:
            _load(_recipe("gb300", observability={"tachometer": tachometer}), _cluster())
        message = str(raised.value)
        assert DEFAULT_ERROR in message
        assert f"{leg}.port={port} collides with observability.tachometer.{exporter}.port" in message

    @pytest.mark.parametrize(
        ("port", "leg", "fix"),
        [
            (9405, "telemetry.cpu_power_exporter", "default_telemetry"),
            (9401, "telemetry.dcgm_exporter", "default_gpu_exporter"),
            (9403, "telemetry.nvswitch_exporter", "default_nvswitch_exporter"),
        ],
        ids=["cpu", "gpu", "nvswitch"],
    )
    def test_worker_ports_moved_onto_a_default_legs_port_fail(self, port, leg, fix, srtslurm):
        """Review finding: port_bases moved the worker HTTP port onto an exporter's."""
        srtslurm(port_bases={"http": port})
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        with pytest.raises(SrtFailure) as raised:
            _load(recipe, _cluster(port_bases={"http": port}))
        message = str(raised.value)
        assert DEFAULT_ERROR in message and f"{leg}.port={port} falls in the worker http ports" in message
        assert "port_bases" in message and fix in message
        assert raised.value.code.value == "recipe_invalid"

    def test_a_dynamo_system_port_collision_is_reported_once(self):
        """Review finding 3: the system port showed up twice, from both port checks."""
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        (system_port,) = _load(recipe, _cluster(default_telemetry=False))._dynamo_system_ports()
        # The default block with its CPU exporter moved onto that port, as a table row could set it.
        resolved = resolve_config_with_defaults(recipe, _cluster())
        resolved["telemetry"]["cpu_power_exporter"] = {"port": system_port}
        with pytest.raises(ValidationError) as raised:
            SrtConfig.Schema().load(resolved)
        assert str(raised.value).count(f"cpu_power_exporter.port={system_port}") == 1

    def test_a_gpu_exporter_on_a_dynamo_system_port_fails(self):
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        (system_port,) = _load(recipe, _cluster(default_telemetry=False))._dynamo_system_ports()
        exporter = {"container_image": ROW_IMAGE, "port": system_port}
        with pytest.raises(ValidationError) as raised:
            _load(recipe, _cluster(default_gpu_exporter=exporter))
        message = str(raised.value)
        assert DEFAULT_ERROR in message and "default_gpu_exporter" in message
        assert message.count(f"dcgm_exporter.port={system_port} collides with a Dynamo system port") == 1

    def test_a_declared_dcgm_exporter_service_fails_naming_both_ways_out(self):
        """The service would run beside the default's GPU exporter, both on port 9401."""
        service = {"name": "dcgm-exporter", "type": "dcgm-exporter", "container": "mirror/dcgm-exporter:1"}
        with pytest.raises(ValidationError) as raised:
            _load(_recipe("gb300", services=[service]), _cluster())
        message = str(raised.value)
        assert DEFAULT_ERROR in message and "services[dcgm-exporter]" in message
        assert "default_gpu_exporter" in message and "telemetry.dcgm_exporter" in message

    @pytest.mark.parametrize(
        ("recipe", "cluster"),
        [
            ({"services": [{"name": "dcgm-exporter", "type": "dcgm-exporter", "enabled": False}]}, {}),
            ({"services": [{"name": "dcgm-exporter", "type": "dcgm-exporter"}]}, {"default_gpu_exporter": None}),
            (
                {
                    "services": [{"name": "dcgm-exporter", "type": "dcgm-exporter"}],
                    "telemetry": {"enabled": True, "dcgm_exporter": {"container_image": "x#dcgm:1", "port": 9400}},
                },
                {},
            ),
        ],
        ids=["service-off", "no-default-gpu-leg", "recipe-own-telemetry"],
    )
    def test_a_dcgm_exporter_service_is_fine_without_a_second_exporter_from_the_default(self, recipe, cluster):
        assert _load(_recipe("gb300") | recipe, _cluster(**cluster)).telemetry.enabled

    @pytest.mark.parametrize("port", [9401, 9403, 9405])
    def test_a_declared_exporter_service_on_a_default_legs_port_fails(self, port):
        service = {"name": "node-exporter", "type": "node-exporter", "options": {"port": port}}
        with pytest.raises(ValidationError) as raised:
            _load(_recipe("gb300", services=[service]), _cluster())
        assert DEFAULT_ERROR in str(raised.value)
        assert f".port={port} collides with services[node-exporter]" in str(raised.value)

    @pytest.mark.parametrize("subdir", ["cpu", "cpu_power", "runs/cpu"])
    def test_a_gpu_directory_the_energy_report_reads_as_cpu_power_fails(self, subdir):
        with pytest.raises(ValidationError) as raised:
            _load(_recipe("gb300", telemetry={"storage_subdir": subdir}), _cluster())
        assert DEFAULT_ERROR in str(raised.value)
        assert "reads samples in a directory of that name as CPU power" in str(raised.value)

    @pytest.mark.parametrize("subdir", ["power/cpu", "power/./cpu"])
    def test_a_row_whose_two_cpu_collectors_share_a_file_is_rejected(self, subdir, tmp_path):
        row = (
            "- name: site\n  gpu_types: [gb300]\n  telemetry:\n    storage_subdir: power\n"
            f"    cpu_power_exporter: {{port: 9405}}\n    cpu_power: {{enabled: true, storage_subdir: {subdir}}}\n"
        )
        with pytest.raises(TelemetryDefaultsError, match="both write power/cpu/samples.csv"):
            _load(_recipe("gb300"), _cluster(default_telemetry=str(_table(tmp_path, row))))

    def test_a_recipe_directory_that_joins_the_rows_cpu_collectors_fails(self, tmp_path):
        row = (
            "- name: site\n  gpu_types: [gb300]\n  telemetry:\n    storage_subdir: power\n"
            "    cpu_power_exporter: {port: 9405}\n    cpu_power: {enabled: true, storage_subdir: watts/cpu}\n"
        )
        cluster = _cluster(default_telemetry=str(_table(tmp_path, row)))
        assert _load(_recipe("gb300"), cluster).telemetry.enabled
        with pytest.raises(ValidationError, match="both write watts/cpu/samples.csv"):
            _load(_recipe("gb300", telemetry={"storage_subdir": "watts"}), cluster)

    def test_worker_ports_elsewhere_leave_the_exporters_alone(self, srtslurm):
        srtslurm(port_bases={"http": 12000})
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        assert _load(recipe, _cluster(port_bases={"http": 12000})).telemetry_legs() == ["GPU", "CPU", "NVSwitch"]

    @pytest.mark.parametrize(
        ("exporter", "problem"),
        [
            (
                {"container_image": "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless", "port": 0},
                "port must be in",
            ),
            ({"container_image": "", "port": 9401}, "container_image must be non-empty"),
        ],
        ids=["port-0", "no-image-no-binary"],
    )
    def test_a_cluster_gpu_exporter_that_is_misconfigured_fails(self, exporter, problem):
        with pytest.raises(ValidationError) as raised:
            _load(_recipe("gb300"), _cluster(default_gpu_exporter=exporter))
        message = str(raised.value)
        assert DEFAULT_ERROR in message and problem in message and "default_gpu_exporter" in message

    def test_a_checkout_without_the_cpu_exporter_fails_naming_make_setup(self, srtslurm, tmp_path):
        bare = _checkout(tmp_path / "bare", cpu_power_exporter=False)
        srtslurm(srtctl_root=str(bare))
        with pytest.raises(SrtFailure) as raised:
            _load(_recipe("gb300"), _cluster())
        message = str(raised.value)
        assert DEFAULT_ERROR in message and "bin/cpu-power-exporter" in message
        assert "make setup ARCH=<compute_arch>" in message and str(bare) in message
        assert raised.value.code.value == "setup_incomplete"

    def test_every_problem_is_listed(self, srtslurm, tmp_path):
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)), port_bases={"http": 9403})
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        with pytest.raises(SrtFailure) as raised:
            _load(recipe, _cluster(port_bases={"http": 9403}))
        message = str(raised.value)
        assert "bin/cpu-power-exporter" in message and "telemetry.nvswitch_exporter.port=9403" in message

    @pytest.mark.parametrize(
        "overrides",
        [
            {"benchmark": {"type": "sglang-bench"}},
            {"observability": {"tachometer": {"storage_subdir": "power"}}},
        ],
        ids=["benchmark-type", "tachometer-subdir"],
    )
    def test_the_same_recipe_with_telemetry_written_by_the_user_still_raises(self, overrides):
        block = {
            "enabled": True,
            "collect_interval_ms": 1000,
            "startup_timeout_seconds": 180.0,
            "storage_subdir": "power",
            "required": False,
            "cpu_power_exporter": {"port": 9405, "source": "auto"},
        }
        with pytest.raises(ValidationError) as raised:
            _load(_recipe("gb300", telemetry=block) | overrides, _cluster())
        assert DEFAULT_ERROR not in str(raised.value)  # main's own message


class TestRowCpuPower:
    """A site row may set ``cpu_power``; a default that is turned off must not leave it behind."""

    ROW = "- name: site\n  gpu_types: [gb300]\n  telemetry:\n    cpu_power: {enabled: true}\n"

    @pytest.mark.parametrize(
        "overrides",
        [
            {"telemetry": {"collect_interval_ms": 0}},
            {"observability": {"tachometer": {"enabled": True, "storage_subdir": "power"}}},
        ],
        ids=["bad-tuning", "tachometer-subdir"],
    )
    def test_a_merged_block_that_cannot_run_fails_with_the_rows_cpu_power_too(self, overrides, tmp_path):
        cluster = _cluster(default_telemetry=str(_table(tmp_path, self.ROW)))
        recipe = _recipe("gb300") | overrides
        # The recipe loads without the default.
        assert not _load(copy.deepcopy(recipe), _cluster(default_telemetry=False)).telemetry.enabled
        with pytest.raises(ValidationError, match=DEFAULT_ERROR):
            _load(copy.deepcopy(recipe), cluster)

    def test_the_row_runs_when_nothing_blocks_it(self, tmp_path):
        cluster = _cluster(default_telemetry=str(_table(tmp_path, self.ROW)))
        config = _load(_recipe("gb300"), cluster)
        assert config.telemetry.cpu_power.enabled and config.telemetry_legs() == ["GPU", "CPU"]

    def test_a_default_that_is_turned_off_resets_cpu_power(self, tmp_path, caplog):
        row = "- name: site\n  gpu_types: [gb300]\n  telemetry:\n    cpu_power: {sample_interval_seconds: 0.5}\n"
        cluster = _cluster(default_telemetry=str(_table(tmp_path, row)))
        with caplog.at_level(logging.WARNING):
            telemetry = _load(_recipe("gb300", benchmark={"type": "sglang-bench"}), cluster).telemetry
        assert "neither GPU nor CPU power can run" in caplog.text
        assert not telemetry.enabled and telemetry.cpu_power == CpuPowerConfig()


class TestResolvedConfigRoundTrip:
    @pytest.mark.parametrize("benchmark_type", ["sa-bench", "sglang-bench"])
    def test_a_dumped_resolved_config_reloads_to_the_same_telemetry(self, benchmark_type):
        benchmark = {"type": benchmark_type}
        if benchmark_type == "sa-bench":
            benchmark |= {"isl": 1024, "osl": 1024, "concurrencies": [8]}
        first = _load(_recipe("gb300", benchmark=benchmark), _cluster(default_nvswitch_exporter=NVSWITCH_EXPORTER))
        # submit.py / lockfile.py resubmit a dump of the resolved config.
        dumped = yaml.safe_load(yaml.safe_dump(SrtConfig.Schema().dump(first)))
        assert dumped["telemetry"]["origin"] == "default"
        second = _load(dumped, _cluster(default_nvswitch_exporter=NVSWITCH_EXPORTER))
        assert second.telemetry == first.telemetry


class TestGpuLegDropped:
    """Where the recipe or cluster shape cannot support GPU power, only that leg goes, with a warning."""

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"benchmark": {"type": "sglang-bench"}}, "benchmark.type"),
            ({"benchmark": {"type": "sa-bench", "isl": 1024, "osl": 1024, "concurrencies": []}}, "concurrencies"),
            (
                {"services": [{"name": "etcd", "type": "etcd", "placement": {"node": "dedicated"}}]},
                "discovery plane",
            ),
        ],
        ids=["benchmark-type", "no-concurrencies", "dedicated-infra"],
    )
    def test_a_benchmark_or_deployment_gpu_power_cannot_measure_keeps_the_other_legs(self, overrides, reason, caplog):
        """As on main, these checks are GPU power's: a CPU-only block loads with any benchmark."""
        recipe = _recipe("gb300") | overrides
        with caplog.at_level(logging.WARNING):
            config, decision = decide_power_default(
                SrtConfig.Schema().load(resolve_config_with_defaults(recipe, _cluster())), preflight=True
            )
        telemetry = config.telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None
        assert telemetry.cpu_power_exporter is not None and telemetry.cpu_power_exporter.port == 9405
        assert config.telemetry_legs() == ["CPU", "NVSwitch"]
        assert GPU_SKIP_WARNING in caplog.text and reason in caplog.text
        assert SKIP_WARNING not in caplog.text
        # The same reason goes to the dry-run table and the job record.
        assert any(line.startswith("GPU power skipped: ") and reason in line for line in decision.reasons)

    @pytest.mark.parametrize("concurrencies", [[8, 8], [0], [-4, 8]], ids=["duplicate", "zero", "negative"])
    def test_bad_concurrencies_fail_naming_the_fix(self, concurrencies):
        """Fixable in the recipe, so an error like the tuning values, not a dropped GPU leg."""
        recipe = _recipe(
            "gb300", benchmark={"type": "sa-bench", "isl": 1024, "osl": 1024, "concurrencies": concurrencies}
        )
        with pytest.raises(ValidationError) as raised:
            _load(recipe, _cluster())
        message = str(raised.value)
        assert DEFAULT_ERROR in message and "benchmark.concurrencies" in message
        assert "[fix: list each benchmark.concurrencies value once, and only positive values]" in message

    def test_bad_concurrencies_do_not_matter_once_the_gpu_leg_is_dropped(self, caplog):
        """An unsupported benchmark drops GPU power first; its concurrencies are then never read."""
        recipe = _recipe("gb300", benchmark={"type": "sglang-bench", "concurrencies": [8, 8]})
        with caplog.at_level(logging.WARNING):
            telemetry = _load(recipe, _cluster()).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None
        assert GPU_SKIP_WARNING in caplog.text and "benchmark.type" in caplog.text

    def test_bad_concurrencies_do_not_matter_without_a_gpu_leg(self):
        """Only GPU power reads the concurrencies; a CPU-only cluster loads as before."""
        recipe = _recipe("gb300", benchmark={"type": "sa-bench", "isl": 1024, "osl": 1024, "concurrencies": [8, 8]})
        telemetry = _load(recipe, _cluster(default_gpu_exporter=None)).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None

    def test_a_cpu_only_cluster_keeps_cpu_power_on_an_unsupported_benchmark(self):
        recipe = _recipe("gb300", benchmark={"type": "sglang-bench"})
        telemetry = _load(recipe, _cluster(default_gpu_exporter=None)).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None
        assert telemetry.cpu_power_exporter.port == 9405

    def test_a_host_binary_cluster_gpu_exporter_keeps_the_other_legs(self, caplog):
        """Review finding: every NVIDIA recipe failed to load on such a cluster."""
        exporter = {"container_image": "", "binary": "configs/dcgm-exporter", "port": 9401}
        with caplog.at_level(logging.WARNING):
            config = _load(_recipe("gb300"), _cluster(default_gpu_exporter=exporter))
        assert config.telemetry.enabled and config.telemetry.dcgm_exporter is None
        assert config.telemetry_legs() == ["CPU", "NVSwitch"]
        assert GPU_SKIP_WARNING in caplog.text and "host binary" in caplog.text

    def test_with_gpu_power_dropped_and_no_cpu_leg_the_default_is_off(self, tmp_path, caplog):
        row = "- name: site\n  gpu_types: [gb300]\n  telemetry:\n    startup_timeout_seconds: 180\n"
        cluster = _cluster(default_telemetry=str(_table(tmp_path, row)))
        with caplog.at_level(logging.WARNING):
            telemetry = _load(_recipe("gb300", benchmark={"type": "sglang-bench"}), cluster).telemetry
        assert not telemetry.enabled
        assert (telemetry.dcgm_exporter, telemetry.cpu_power_exporter) == (None, None)
        assert "neither GPU nor CPU power can run" in caplog.text

    def test_a_default_that_is_off_does_not_fail_on_a_tuning_value(self, tmp_path):
        """Nothing of the default runs, so nothing of it is checked: the recipe loads as on main."""
        row = "- name: site\n  gpu_types: [gb300]\n  telemetry:\n    startup_timeout_seconds: 180\n"
        cluster = _cluster(default_telemetry=str(_table(tmp_path, row)))
        recipe = _recipe("gb300", benchmark={"type": "sglang-bench"}, telemetry={"collect_interval_ms": 0})
        assert not _load(recipe, cluster).telemetry.enabled

    def test_a_recipe_written_block_with_the_same_problem_still_raises(self):
        """The leg drop is the default's; a user who asked for GPU power gets the error."""
        exporter = {"container_image": "", "binary": "configs/dcgm-exporter", "port": 9401}
        block = {"enabled": True, "cpu_power_exporter": {"port": 9405}}
        with pytest.raises(ValidationError, match="container_image must be non-empty"):
            _load(_recipe("gb300", telemetry=block), _cluster(default_gpu_exporter=exporter))


class TestRequiredNeedsGpuPower:
    """``required`` is enforced on GPU power only, so without that leg it would silently mean nothing."""

    @pytest.mark.parametrize(
        ("overrides", "cluster", "reason"),
        [
            ({"benchmark": {"type": "sglang-bench"}}, {}, "benchmark.type"),
            ({"benchmark": {"type": "custom", "command": "true"}}, {}, "benchmark.concurrencies"),
            (
                {"services": [{"name": "etcd", "type": "etcd", "placement": {"node": "dedicated"}}]},
                {},
                "discovery plane",
            ),
            (
                {},
                {"default_gpu_exporter": {"container_image": "", "binary": "configs/dcgm-exporter", "port": 9401}},
                "host binary",
            ),
            ({}, {"default_gpu_exporter": None}, "default_gpu_exporter: null"),
        ],
        ids=["benchmark-type", "no-concurrencies", "dedicated-infra", "host-binary", "cluster-null"],
    )
    def test_required_without_a_gpu_leg_fails_naming_why(self, overrides, cluster, reason, caplog):
        recipe = _recipe("gb300", telemetry={"required": True}) | overrides
        with caplog.at_level(logging.WARNING), pytest.raises(ValidationError) as raised:
            _load(recipe, _cluster(**cluster))
        message = str(raised.value)
        assert DEFAULT_ERROR in message and "telemetry.required" in message and reason in message
        assert "set telemetry.required: false" in message
        # It fails, so nothing says the job carries on without the leg.
        assert GPU_SKIP_WARNING not in caplog.text

    @pytest.mark.parametrize("telemetry", [None, {"required": False}], ids=["unset", "false"])
    def test_without_required_the_other_legs_still_run(self, telemetry):
        recipe = _recipe("gb300", telemetry=telemetry, benchmark={"type": "sglang-bench"})
        assert _load(recipe, _cluster()).telemetry_legs() == ["CPU", "NVSwitch"]

    def test_required_fails_when_no_leg_is_left(self, tmp_path):
        """The default would otherwise turn itself off, taking the recipe's demand with it."""
        row = "- name: site\n  gpu_types: [gb300]\n  telemetry:\n    startup_timeout_seconds: 180\n"
        cluster = _cluster(default_telemetry=str(_table(tmp_path, row)))
        with pytest.raises(ValidationError, match="telemetry.required"):
            _load(_recipe("gb300", telemetry={"required": True}, benchmark={"type": "sglang-bench"}), cluster)

    def test_the_error_lists_the_other_problems_too(self):
        telemetry = {"required": True, "collect_interval_ms": 0}
        with pytest.raises(ValidationError) as raised:
            _load(_recipe("gb300", telemetry=telemetry, benchmark={"type": "sglang-bench"}), _cluster())
        message = str(raised.value)
        assert "telemetry.required" in message and "telemetry.collect_interval_ms must be positive" in message

    def test_enabled_false_wins_over_required(self):
        telemetry = {"enabled": False, "required": True}
        recipe = _recipe("gb300", telemetry=telemetry, benchmark={"type": "sglang-bench"})
        assert not _load(recipe, _cluster()).telemetry.enabled


class TestEvalOnly:
    """Review finding: EVAL_ONLY runs lost the Tachometer DCGM exporter to a power stage that never starts."""

    @pytest.mark.parametrize("written_by", ["default", "recipe"])
    def test_the_tachometer_keeps_its_dcgm_exporter_under_eval_only(self, written_by, monkeypatch):
        block = None if written_by == "default" else {"enabled": True, "cpu_power_exporter": {"port": 9405}}
        config = _load(_recipe("gb300", telemetry=block), _cluster())
        assert config.telemetry.enabled and config.telemetry.dcgm_exporter is not None

        monkeypatch.setenv("EVAL_ONLY", "true")
        assert not power_telemetry_runs(config)
        assert DCGM_EXPORTER_SERVICE_NAME in [entry.service.name for entry in effective_services(config)]

        monkeypatch.setenv("EVAL_ONLY", "false")
        assert power_telemetry_runs(config)
        assert DCGM_EXPORTER_SERVICE_NAME not in [entry.service.name for entry in effective_services(config)]


class TestPreflight:
    """Review finding: preflight checked the image of a default the schema had already turned off."""

    @staticmethod
    def _telemetry_issues(recipe, cluster):
        (result,) = preflight_config_variants(recipe, cluster_config=cluster)
        return [issue for issue in result.errors if issue.field.startswith("telemetry")]

    def test_a_dropped_gpu_leg_has_no_image_to_check(self):
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        recipe = _recipe("gb300", benchmark={"type": "sglang-bench"})
        assert _load(recipe, cluster).telemetry_legs() == ["CPU", "NVSwitch"]
        assert self._telemetry_issues(recipe, cluster) == []

    @pytest.mark.parametrize(
        ("key", "field"),
        [
            ("default_gpu_exporter", "telemetry.dcgm_exporter"),
            ("default_nvswitch_exporter", "telemetry.nvswitch_exporter"),
        ],
        ids=["gpu", "nvswitch"],
    )
    def test_a_missing_local_image_fails_the_submit_and_is_a_preflight_finding(self, key, field):
        cluster = _cluster(**{key: {"container_image": "/missing/exporter.sqsh", "port": 9410}})
        with pytest.raises(SrtFailure) as raised:
            _load(_recipe("gb300"), cluster)
        message = str(raised.value)
        assert DEFAULT_ERROR in message
        assert f"{field}.container_image '/missing/exporter.sqsh' is a local container path" in message
        assert key in message and "--no-preflight" in message
        assert raised.value.code.value == "preflight_failed"
        # `srtctl preflight` lists it beside the recipe's other findings.
        assert [issue.field for issue in self._telemetry_issues(_recipe("gb300"), cluster)] == [
            f"{field}.container_image"
        ]

    def test_a_local_gpu_image_that_exists_keeps_the_gpu_leg(self, tmp_path):
        image = tmp_path / "dcgm-exporter.sqsh"
        image.touch()
        cluster = _cluster(default_gpu_exporter={"container_image": str(image), "port": 9401})
        assert _load(_recipe("gb300"), cluster).telemetry.dcgm_exporter.container_image == str(image)
        assert self._telemetry_issues(_recipe("gb300"), cluster) == []

    def test_with_preflight_off_a_missing_local_gpu_image_is_left_to_the_compute_node(self, caplog):
        """Clusters with ``preflight: false`` keep images on the compute nodes only."""
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        with caplog.at_level(logging.WARNING):
            telemetry = _load(_recipe("gb300"), cluster, preflight=False).telemetry
        assert telemetry.enabled and telemetry.cpu_power_exporter is not None
        assert telemetry.dcgm_exporter.container_image == "/missing/dcgm-exporter.sqsh"
        assert GPU_SKIP_WARNING not in caplog.text

    def test_every_override_variant_is_decided_and_checked(self):
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        base = {key: value for key, value in _recipe("gb300").items() if key != "schema"}
        raw = {"schema": 2, "base": base, "override_a": {"name": "a"}, "override_b": {"name": "b"}}
        results = preflight_config_variants(raw, cluster_config=cluster)
        assert [result.variant for result in results] == ["a", "b"]
        for result in results:
            assert [i.field for i in result.errors if i.field.startswith("telemetry")] == [
                "telemetry.dcgm_exporter.container_image"
            ]

    def test_a_problem_the_submit_fails_on_is_a_preflight_finding_for_that_variant(self, srtslurm, tmp_path):
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        (result,) = preflight_config_variants(_recipe("gb300"), cluster_config=_cluster())
        assert not result.ok
        assert any(DEFAULT_ERROR in issue.message and "make setup" in issue.message for issue in result.errors)

    def test_a_recipe_written_block_with_a_missing_image_is_still_reported(self):
        block = {"enabled": True, "dcgm_exporter": {"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401}}
        issues = self._telemetry_issues(_recipe("gb300", telemetry=block), _cluster())
        assert [issue.field for issue in issues] == ["telemetry.dcgm_exporter.container_image"]


class TestCheckoutCheckCache:
    """Review finding 4: the binary check is cached, but never past a change to the checkout."""

    def test_repeated_loads_run_the_check_once(self, monkeypatch):
        calls = []
        real = setup_checks.arch_from_binary
        monkeypatch.setattr(setup_checks, "arch_from_binary", lambda path: calls.append(path) or real(path))
        for _ in range(3):
            assert _load(_recipe("gb300"), _cluster()).telemetry.cpu_power_exporter is not None
        assert len(calls) <= 1

    def test_a_chmod_after_a_load_is_seen(self, srtslurm, tmp_path):
        root = _checkout(tmp_path / "tree", cpu_power_exporter=True)
        srtslurm(srtctl_root=str(root))
        assert _load(_recipe("gb300"), _cluster()).telemetry.cpu_power_exporter is not None
        (root / "bin" / "cpu-power-exporter").chmod(0o644)
        with pytest.raises(SrtFailure, match="present but not executable"):
            _load(_recipe("gb300"), _cluster())


class TestHostChecksAtSubmit:
    """Loading reads only the config; the submit host's checks run in decide_power_default."""

    def test_loading_reads_nothing_from_the_host(self, srtslurm, tmp_path, caplog):
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        with caplog.at_level(logging.WARNING):
            loaded = SrtConfig.Schema().load(resolve_config_with_defaults(_recipe("gb300"), cluster))
        assert loaded.telemetry.from_default
        assert loaded.telemetry.dcgm_exporter is not None and loaded.telemetry.cpu_power_exporter is not None
        assert "Power telemetry default" not in caplog.text

    def test_a_recipe_s_own_block_is_not_checked_on_the_host(self, srtslurm, tmp_path):
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        block = {"enabled": True, "cpu_power_exporter": {"port": 9405}}
        loaded = SrtConfig.Schema().load(resolve_config_with_defaults(_recipe("gb300", telemetry=block), _cluster()))
        again, decision = decide_power_default(loaded, preflight=True)
        assert again is loaded
        assert not decision.applied and decision.cpu

    def test_a_hand_written_origin_is_treated_as_srtctl_s_own_block(self):
        """``origin`` is documented as internal: a block carrying it is not filled again, and stays lenient."""
        block = {"enabled": True, "origin": "default", "cpu_power_exporter": {"port": 9405}}
        recipe = _recipe("mi355x", telemetry=block, benchmark={"type": "sglang-bench"})
        resolved = resolve_config_with_defaults(recipe, _cluster())
        assert resolved["telemetry"]["origin"] == "default"
        telemetry = _load(recipe, _cluster()).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None and telemetry.cpu_power_exporter is not None


class TestDefaultReasonsField:
    """The gate's reasons are a declared ``SrtConfig`` field, read directly: a rename fails loudly."""

    def test_the_reasons_are_a_declared_field_left_out_of_the_schema(self):
        field = {f.name: f for f in dataclasses.fields(SrtConfig)}.get("_telemetry_default_reasons")
        assert field is not None and not field.init and field.default == ()
        recipe = _recipe("gb300", benchmark={"type": "sglang-bench"})
        config = _load(recipe, _cluster())
        assert config._telemetry_default_reasons
        assert "_telemetry_default_reasons" not in SrtConfig.Schema().dump(config)

    def test_a_recipe_without_the_default_carries_no_reasons(self):
        config = _load(_recipe("gb300", telemetry={"enabled": False}), _cluster())
        assert config._telemetry_default_reasons == ()

    def test_the_power_default_module_reads_the_field_without_getattr(self):
        """CLAUDE.md: no ``getattr`` probing in src/; a default hides a rename."""
        source = Path(power_default_module.__file__).read_text()
        assert "getattr(config" not in source

    def test_other_modules_read_the_reasons_through_a_public_property(self):
        config = _load(_recipe("gb300", benchmark={"type": "sglang-bench"}), _cluster())
        assert isinstance(SrtConfig.__dict__.get("telemetry_default_reasons"), property)
        assert config.telemetry_default_reasons == config._telemetry_default_reasons
        assert config.telemetry_default_reasons

    def test_the_power_default_module_uses_no_private_srtconfig_name(self):
        """Other modules read SrtConfig through public names (``config.infra_dedicated_node``, ...)."""
        source = Path(power_default_module.__file__).read_text()
        assert "config._" not in source


class TestClusterConfigCache:
    """load_cluster_config caches by the resolved file and its bytes; what it records survives that."""

    def test_symlinks_to_one_file_keep_their_own_directory(self, tmp_path, monkeypatch):
        """Equal cache keys, different sites: a relative default_telemetry is read beside each symlink."""
        shared = tmp_path / "shared.yaml"
        shared.write_text("default_gpu_type: h100\ndefault_telemetry: site.yaml\n")
        for site in ("a", "b", "a"):
            directory = tmp_path / site
            directory.mkdir(exist_ok=True)
            link = directory / "srtslurm.yaml"
            if not link.is_symlink():
                link.symlink_to(shared)
            monkeypatch.setenv("SRTSLURM_CONFIG", str(link))
            cluster = core_config.load_cluster_config()
            assert cluster is not None
            assert table_path(cluster) == directory / "site.yaml"

    def test_a_cached_load_keeps_the_written_keys_and_is_independent(self, tmp_path, monkeypatch):
        text = "default_gpu_type: h100\ndefault_nvswitch_exporter: null\n"
        first = _srtslurm_yaml(tmp_path, monkeypatch, text)
        first["default_gpu_exporter"]["port"] = 1
        second = core_config.load_cluster_config()
        assert second is not None and second is not first
        assert second["default_gpu_exporter"]["port"] != 1
        assert cluster_wrote(second, "default_nvswitch_exporter")
        assert not cluster_wrote(second, "default_gpu_exporter")


def test_deciding_the_default_does_not_import_the_energy_report(tmp_path):
    """Every submit on a table GPU type takes this path; numpy would add its import time to each."""
    checkout = _checkout(tmp_path / "site", cpu_power_exporter=True)
    (checkout / TABLE_RELATIVE_PATH).write_text(REPO_TABLE.read_text())
    cluster = tmp_path / "srtslurm.yaml"
    cluster.write_text(f"srtctl_root: {checkout}\n")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(_recipe("gb300")))
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from srtctl.core.config import load_cluster_config, load_config\n"
        "from srtctl.core.power_default import prepare_power_default\n"
        "recipe = Path(sys.argv[1])\n"
        "_config, decision, _text = prepare_power_default(\n"
        "    recipe.read_text(), load_config(recipe), preflight=False, cluster_config=load_cluster_config()\n"
        ")\n"
        "assert decision.applied and decision.gpu, decision\n"
        "loaded = {'numpy', 'srtctl.analysis.power_energy_report'} & set(sys.modules)\n"
        "assert not loaded, sorted(loaded)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(recipe)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "SRTSLURM_CONFIG": str(cluster)},
    )
    assert result.returncode == 0, result.stderr


class TestReloadKeepsTheDecidedImages:
    """containers: aliases resolve once, at submit; the job's srtslurm.yaml cannot swap a decided image."""

    def test_an_alias_of_the_decided_image_is_not_applied_again(self):
        decided = resolve_config_with_defaults(_recipe("gb300"), _cluster())
        reloaded = resolve_config_with_defaults(decided, _cluster(containers={ROW_IMAGE: "/other/image.sqsh"}))
        for leg in ("dcgm_exporter", "nvswitch_exporter"):
            assert reloaded["telemetry"][leg]["container_image"] == ROW_IMAGE

    def test_the_rest_of_the_recipe_still_resolves(self):
        decided = resolve_config_with_defaults(_recipe("gb300"), _cluster())
        reloaded = resolve_config_with_defaults(decided, _cluster(containers={"/image": "/node/image.sqsh"}))
        assert reloaded["model"]["container"] == "/node/image.sqsh"

    def test_an_alias_in_the_cluster_exporter_resolves_at_submit(self):
        cluster = _cluster(
            containers={"dcgm": "/images/dcgm.sqsh"}, default_gpu_exporter={"container_image": "dcgm", "port": 9401}
        )
        telemetry = resolve_config_with_defaults(_recipe("gb300"), cluster)["telemetry"]
        assert telemetry["dcgm_exporter"]["container_image"] == "/images/dcgm.sqsh"


class TestDefaultSampling:
    """The default samples GPU power as often as it scrapes: 100 ms costs about 2% decode ITL on GB300."""

    @pytest.mark.parametrize(
        ("telemetry", "cluster", "interval"),
        [
            (None, {}, 1000),
            (None, {"default_gpu_exporter": CLUSTER_GPU_EXPORTER}, 1000),
            ({"collect_interval_ms": 100}, {}, 100),
            ({"enabled": True, "cpu_power_exporter": None}, {}, 100),
        ],
        ids=["row", "cluster-exporter", "recipe-tuning", "recipe-own-block-as-on-main"],
    )
    def test_the_gpu_exporter_command(self, telemetry, cluster, interval):
        config = _load(_recipe("gb300", telemetry=telemetry), _cluster(**cluster))
        command = resolve_exporter_command(
            config.telemetry.dcgm_exporter, dcgm_exporter_command_template(config.telemetry)
        )
        assert f"--collect-interval={interval} " in command

    def test_a_command_in_the_cluster_exporter_wins(self):
        exporter = {**CLUSTER_GPU_EXPORTER, "command": "dcgm-exporter --collect-interval=500 --address :{port}"}
        config = _load(_recipe("gb300"), _cluster(default_gpu_exporter=exporter))
        command = resolve_exporter_command(
            config.telemetry.dcgm_exporter, dcgm_exporter_command_template(config.telemetry)
        )
        assert command == "dcgm-exporter --collect-interval=500 --address :19401"
