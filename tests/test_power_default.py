# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The power telemetry default: CPU, GPU and NVSwitch power on by default, by GPU type, from a table.

``resolve_config_with_defaults`` (core/config.py) looks the recipe's GPU type up in the table
(core/telemetry_defaults.py, configs/telemetry-defaults.yaml) and, for a block that names no power
component, fills the row in, marked ``origin: default``, after loading the recipe as written. Loading
drops what the config alone shows cannot run (``SrtConfig._apply_telemetry_default_gate``) and
``decide_power_default`` (core/power_default.py) what the submit host cannot run: a whole-run blocker
turns the block off, a leg's blocker drops that leg, each with a warning. Setup, preflight and the
launch read that decision. tests/test_power_default_persist.py covers how submit writes it into the
job's runtime config.
"""

import copy
import logging
from pathlib import Path

import pytest
import yaml
from marshmallow import ValidationError

import srtctl.core.config as core_config
from srtctl.cli.submit import validate_setup
from srtctl.core import setup_checks
from srtctl.core.config import generate_override_configs, resolve_config_with_defaults
from srtctl.core.power_default import decide_power_default
from srtctl.core.schema import (
    DEFAULT_DCGM_EXPORTER,
    ClusterConfig,
    CpuPowerConfig,
    SrtConfig,
    power_telemetry_runs,
)
from srtctl.core.telemetry_defaults import TABLE_RELATIVE_PATH, TelemetryDefaultsError
from srtctl.core.validation import preflight_config_variants
from srtctl.services.implicit import DCGM_EXPORTER_SERVICE_NAME, effective_services

SKIP_WARNING = "Power telemetry default skipped"
GPU_SKIP_WARNING = "Power telemetry default: GPU power skipped"
CPU_SKIP_WARNING = "Power telemetry default: CPU power skipped"
NVSWITCH_SKIP_WARNING = "Power telemetry default: NVSwitch power skipped"

REPO_TABLE = Path(__file__).resolve().parents[1] / TABLE_RELATIVE_PATH
NVSWITCH_EXPORTER = {"container_image": "nvcr.io#nvidia/k8s/dcgm-exporter:4.5.2-4.8.1-distroless", "port": 9402}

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
    """A cluster config as load_cluster_config returns it: srtslurm.yaml loaded and dumped back.

    The table is this repo's configs/telemetry-defaults.yaml unless ``default_telemetry`` says otherwise.
    """
    schema = ClusterConfig.Schema()
    return schema.dump(schema.load(settings))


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
            "startup_timeout_seconds": 180,
            "cpu_power_exporter": {"port": 9405, "source": "auto"},
            "enabled": True,
            "origin": "default",
            "dcgm_exporter": ClusterConfig.Schema().dump(ClusterConfig())["default_gpu_exporter"],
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

    def test_a_relative_table_path_is_read_next_to_srtslurm_yaml(self, tmp_path, monkeypatch):
        (tmp_path / "srtslurm.yaml").write_text("default_telemetry: site-table.yaml\n")
        _table(
            tmp_path,
            "- name: site\n  gpu_types: [gb300]\n  telemetry: {startup_timeout_seconds: 240}\n",
            "site-table.yaml",
        )
        monkeypatch.setenv("SRTSLURM_CONFIG", str(tmp_path / "srtslurm.yaml"))
        telemetry = _load(_recipe("gb300"), _cluster(default_telemetry="site-table.yaml")).telemetry
        assert telemetry.startup_timeout_seconds == 240

    def test_a_checkout_without_the_table_gets_no_default(self, tmp_path, caplog):
        cluster = _cluster(srtctl_root=str(tmp_path / "old-checkout"))
        with caplog.at_level(logging.INFO, logger="srtctl.core.config"):
            assert "telemetry" not in resolve_config_with_defaults(_recipe("gb300"), cluster)
        assert "no power telemetry default table at" in caplog.text

    @pytest.mark.parametrize("setting", ["missing/site-table.yaml", "disabled", "none"])
    def test_a_named_table_that_does_not_exist_fails_naming_the_path(self, setting, tmp_path, monkeypatch):
        """Only the unset key falls back to "no default"; a path the cluster wrote must exist."""
        (tmp_path / "srtslurm.yaml").write_text(f"default_telemetry: {setting}\n")
        monkeypatch.setenv("SRTSLURM_CONFIG", str(tmp_path / "srtslurm.yaml"))
        with pytest.raises(TelemetryDefaultsError) as raised:
            resolve_config_with_defaults(_recipe("gb300"), _cluster(default_telemetry=setting))
        assert str(tmp_path / setting) in str(raised.value) and "does not exist" in str(raised.value)
        # A recipe that makes its own power choice never asks for the table.
        resolve_config_with_defaults(
            _recipe("gb300", telemetry={"enabled": False}), _cluster(default_telemetry=setting)
        )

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
            ({"collect_interval_ms": 60000}, "collect_interval_ms=60000"),
            ({"startup_timeout_seconds": -1}, "startup_timeout_seconds"),
            ({"storage_subdir": "../out"}, "storage_subdir"),
        ],
        ids=["join-timeout", "interval", "startup-timeout", "storage-subdir"],
    )
    def test_a_bad_tuning_value_skips_the_default_and_keeps_the_value(self, block, key, caplog):
        """Main never validated these with telemetry off; the default must not start failing them."""
        with caplog.at_level(logging.WARNING):
            telemetry = _load(_recipe("gb300", telemetry=copy.deepcopy(block)), _cluster()).telemetry
        assert not telemetry.enabled
        assert SKIP_WARNING in caplog.text and key in caplog.text
        for name, value in block.items():
            assert getattr(telemetry, name) == value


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


class TestGpuExporter:
    def test_unset_cluster_exporter_falls_back_to_the_built_in_one(self):
        exporter = _load(_recipe("gb300"), _cluster()).telemetry.dcgm_exporter
        assert (exporter.container_image, exporter.port) == (DEFAULT_DCGM_EXPORTER.container_image, 9401)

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
    """The cluster's default_nvswitch_exporter is a third leg of the default, dropped on its own."""

    def test_a_cluster_nvswitch_exporter_joins_the_default(self):
        config = _load(_recipe("gb300"), _cluster(default_nvswitch_exporter=NVSWITCH_EXPORTER))
        assert config.telemetry_legs() == ["GPU", "CPU", "NVSwitch"]
        assert config.telemetry.nvswitch_exporter.port == 9402

    def test_without_a_cluster_nvswitch_exporter_there_is_no_nvswitch_leg(self):
        assert _load(_recipe("gb300"), _cluster()).telemetry_legs() == ["GPU", "CPU"]

    def test_a_port_clash_with_the_cpu_exporter_drops_nvswitch_only(self, caplog):
        cluster = _cluster(default_nvswitch_exporter={**NVSWITCH_EXPORTER, "port": 9405})
        with caplog.at_level(logging.WARNING):
            config = _load(_recipe("gb300"), cluster)
        assert config.telemetry_legs() == ["GPU", "CPU"]
        assert NVSWITCH_SKIP_WARNING in caplog.text and "collides with telemetry.cpu_power_exporter.port" in caplog.text

    def test_a_host_native_exporter_without_a_command_drops_nvswitch_only(self, caplog):
        exporter = {"container_image": "", "binary": "/usr/bin/dcgm-exporter", "port": 9402}
        with caplog.at_level(logging.WARNING):
            config = _load(_recipe("gb300"), _cluster(default_nvswitch_exporter=exporter))
        assert config.telemetry_legs() == ["GPU", "CPU"]
        assert NVSWITCH_SKIP_WARNING in caplog.text and "command is required" in caplog.text

    def test_nvswitch_goes_when_neither_gpu_nor_cpu_power_can_run(self, srtslurm, tmp_path, caplog):
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        cluster = _cluster(default_gpu_exporter=None, default_nvswitch_exporter=NVSWITCH_EXPORTER)
        with caplog.at_level(logging.WARNING):
            telemetry = _load(_recipe("gb300"), cluster).telemetry
        assert not telemetry.enabled and telemetry.nvswitch_exporter is None
        assert "neither GPU nor CPU power can run" in caplog.text

    def test_a_recipe_written_block_with_a_bad_cluster_nvswitch_exporter_still_raises(self):
        exporter = {"container_image": "", "binary": "/usr/bin/dcgm-exporter", "port": 9402}
        block = {"enabled": True, "cpu_power_exporter": {"port": 9405}}
        with pytest.raises(ValidationError, match="command is required"):
            _load(_recipe("gb300", telemetry=block), _cluster(default_nvswitch_exporter=exporter))


class TestBlockedDefaultWarnsAndTurnsOff:
    """Whole-run blockers: no leg can run."""

    def test_a_shared_storage_subdir_skips_the_default_and_the_recipe_loads(self, caplog):
        recipe = _recipe("gb300", observability={"tachometer": {"storage_subdir": "power"}})
        with caplog.at_level(logging.WARNING):
            telemetry = _load(recipe, _cluster(default_nvswitch_exporter=NVSWITCH_EXPORTER)).telemetry
        assert not telemetry.enabled
        # Off clears every leg, so the block cannot read as a configured exporter.
        assert (telemetry.dcgm_exporter, telemetry.cpu_power_exporter, telemetry.nvswitch_exporter) == (None,) * 3
        assert telemetry.from_default
        assert SKIP_WARNING in caplog.text and "storage_subdir" in caplog.text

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
        with pytest.raises(ValidationError):
            _load(_recipe("gb300", telemetry=block) | overrides, _cluster())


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
    def test_a_whole_run_blocker_turns_the_rows_cpu_power_off_too(self, overrides, tmp_path, caplog):
        cluster = _cluster(default_telemetry=str(_table(tmp_path, self.ROW)))
        recipe = _recipe("gb300") | overrides
        # The recipe loads without the default, so it must load with it.
        assert not _load(copy.deepcopy(recipe), _cluster(default_telemetry=False)).telemetry.enabled
        with caplog.at_level(logging.WARNING):
            telemetry = _load(copy.deepcopy(recipe), cluster).telemetry
        assert SKIP_WARNING in caplog.text
        assert not telemetry.enabled and telemetry.cpu_power == CpuPowerConfig()

    def test_the_row_runs_when_nothing_blocks_it(self, tmp_path):
        cluster = _cluster(default_telemetry=str(_table(tmp_path, self.ROW)))
        config = _load(_recipe("gb300"), cluster)
        assert config.telemetry.cpu_power.enabled and config.telemetry_legs() == ["GPU", "CPU"]

    def test_a_default_the_host_turns_off_resets_cpu_power(self, srtslurm, tmp_path):
        row = (
            "- name: site\n  gpu_types: [gb300]\n  telemetry:\n"
            "    cpu_power: {sample_interval_seconds: 0.5}\n    cpu_power_exporter: {port: 9405}\n"
        )
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        cluster = _cluster(default_telemetry=str(_table(tmp_path, row)), default_gpu_exporter=None)
        telemetry = _load(_recipe("gb300"), cluster).telemetry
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


class TestOneLegDropped:
    """A blocker that only one leg hits drops that leg; the others keep running."""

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
    def test_a_benchmark_or_deployment_gpu_power_cannot_measure_keeps_cpu_power(self, overrides, reason, caplog):
        """As on main, these checks are GPU power's: a CPU-only block loads with any benchmark."""
        recipe = _recipe("gb300") | overrides
        with caplog.at_level(logging.WARNING):
            telemetry = _load(recipe, _cluster()).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None
        assert telemetry.cpu_power_exporter is not None and telemetry.cpu_power_exporter.port == 9405
        assert GPU_SKIP_WARNING in caplog.text and reason in caplog.text
        assert SKIP_WARNING not in caplog.text

    def test_a_cpu_only_cluster_keeps_cpu_power_on_an_unsupported_benchmark(self):
        recipe = _recipe("gb300", benchmark={"type": "sglang-bench"})
        telemetry = _load(recipe, _cluster(default_gpu_exporter=None)).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None
        assert telemetry.cpu_power_exporter.port == 9405

    def test_a_checkout_without_the_cpu_exporter_keeps_gpu_power(self, srtslurm, tmp_path, caplog):
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        with caplog.at_level(logging.WARNING):
            telemetry = _load(_recipe("gb300"), _cluster()).telemetry
        assert telemetry.enabled
        assert telemetry.cpu_power_exporter is None
        assert telemetry.dcgm_exporter is not None
        assert CPU_SKIP_WARNING in caplog.text and "bin/cpu-power-exporter" in caplog.text

    def test_setup_then_passes_on_that_checkout(self, srtslurm, tmp_path):
        """Review finding: srtctl apply failed setup_incomplete on the optional binary."""
        bare = _checkout(tmp_path / "bare", cpu_power_exporter=False)
        srtslurm(srtctl_root=str(bare))
        validate_setup(bare, _load(_recipe("gb300"), _cluster()))

    @pytest.mark.parametrize(
        "exporter",
        [
            {"container_image": "", "binary": "configs/dcgm-exporter", "port": 9401},
            {"container_image": "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless", "port": 0},
        ],
        ids=["host-native", "port-0"],
    )
    def test_a_cluster_gpu_exporter_power_cannot_use_keeps_cpu_power(self, exporter, caplog):
        """Review finding: every NVIDIA recipe failed to load on such a cluster."""
        with caplog.at_level(logging.WARNING):
            telemetry = _load(_recipe("gb300"), _cluster(default_gpu_exporter=exporter)).telemetry
        assert telemetry.enabled
        assert telemetry.dcgm_exporter is None
        assert telemetry.cpu_power_exporter.port == 9405
        assert GPU_SKIP_WARNING in caplog.text

    def test_a_tachometer_dcgm_exporter_keeps_cpu_power(self, caplog):
        tachometer = {"dcgm_exporter": {"container_image": "x#dcgm:1", "port": 9401}}
        recipe = _recipe("gb300", observability={"tachometer": tachometer})
        with caplog.at_level(logging.WARNING):
            telemetry = _load(recipe, _cluster()).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None and telemetry.cpu_power_exporter is not None
        assert GPU_SKIP_WARNING in caplog.text and "shared DCGM exporter" in caplog.text

    @pytest.mark.parametrize(
        "exporter", ["node_exporter", "process_exporter"], ids=["node-exporter", "process-exporter"]
    )
    def test_a_tachometer_exporter_on_9405_keeps_gpu_power(self, exporter, caplog):
        """Review finding (process exporter): the CPU exporter shared its port without a warning."""
        tachometer = {exporter: {"container_image": "x#exporter:1", "port": 9405}}
        recipe = _recipe("gb300", observability={"tachometer": tachometer})
        with caplog.at_level(logging.WARNING):
            telemetry = _load(recipe, _cluster()).telemetry
        assert telemetry.enabled and telemetry.cpu_power_exporter is None and telemetry.dcgm_exporter is not None
        assert CPU_SKIP_WARNING in caplog.text and f"tachometer.{exporter}" in caplog.text

    def test_worker_ports_moved_onto_9405_keep_gpu_power(self, srtslurm, caplog):
        """Review finding: port_bases moved the worker HTTP port onto the CPU exporter's."""
        srtslurm(port_bases={"http": 9405})
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        with caplog.at_level(logging.WARNING):
            telemetry = _load(recipe, _cluster(port_bases={"http": 9405})).telemetry
        assert telemetry.enabled and telemetry.cpu_power_exporter is None and telemetry.dcgm_exporter is not None
        assert CPU_SKIP_WARNING in caplog.text and "worker http ports" in caplog.text

    def test_worker_ports_moved_onto_the_gpu_exporter_drop_gpu_power(self, srtslurm, caplog):
        """Review finding: the GPU exporter port was not checked against port_bases; CPU and NVSwitch were."""
        srtslurm(port_bases={"http": 9401})
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        with caplog.at_level(logging.WARNING):
            telemetry = _load(recipe, _cluster(port_bases={"http": 9401})).telemetry
        assert telemetry.dcgm_exporter is None
        assert GPU_SKIP_WARNING in caplog.text
        assert "telemetry.dcgm_exporter.port=9401 falls in the worker http ports" in caplog.text

    def test_a_dynamo_system_port_collision_is_reported_once(self, caplog):
        """Review finding 3: the system port showed up twice, from both port checks."""
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        (system_port,) = _load(recipe, _cluster(default_telemetry=False))._dynamo_system_ports()
        # The default block with its CPU exporter moved onto that port, as a table row could set it.
        resolved = resolve_config_with_defaults(recipe, _cluster())
        resolved["telemetry"]["cpu_power_exporter"] = {"port": system_port}
        with caplog.at_level(logging.WARNING):
            telemetry = decide_power_default(SrtConfig.Schema().load(resolved), preflight=True)[0].telemetry
        assert telemetry.cpu_power_exporter is None
        assert caplog.text.count(f"cpu_power_exporter.port={system_port}") == 1

    def test_worker_ports_elsewhere_leave_the_cpu_exporter_alone(self, srtslurm):
        srtslurm(port_bases={"http": 12000})
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        telemetry = _load(recipe, _cluster(port_bases={"http": 12000})).telemetry
        assert telemetry.cpu_power_exporter is not None and telemetry.cpu_power_exporter.port == 9405

    def test_with_both_legs_dropped_the_default_is_off(self, srtslurm, tmp_path, caplog):
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        with caplog.at_level(logging.WARNING):
            telemetry = _load(_recipe("gb300"), _cluster(default_gpu_exporter=None)).telemetry
        assert not telemetry.enabled
        assert (telemetry.dcgm_exporter, telemetry.cpu_power_exporter) == (None, None)
        assert "neither GPU nor CPU power can run" in caplog.text

    def test_a_recipe_written_block_with_the_same_problem_still_raises(self):
        """The leg drops are the default's; a user who asked for GPU power gets the error."""
        exporter = {"container_image": "", "binary": "configs/dcgm-exporter", "port": 9401}
        block = {"enabled": True, "cpu_power_exporter": {"port": 9405}}
        with pytest.raises(ValidationError, match="container_image must be non-empty"):
            _load(_recipe("gb300", telemetry=block), _cluster(default_gpu_exporter=exporter))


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

    def test_a_skipped_default_has_no_image_to_check(self):
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        recipe = _recipe("gb300", benchmark={"type": "sglang-bench"})
        assert self._telemetry_issues(recipe, cluster) == []

    def test_a_dropped_gpu_leg_has_no_image_to_check(self):
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 0})
        assert self._telemetry_issues(_recipe("gb300"), cluster) == []

    def test_a_missing_local_gpu_image_drops_the_gpu_leg_and_preflight_passes(self, caplog):
        """Review finding: preflight failed a recipe that never asked for telemetry on the cluster's image."""
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        with caplog.at_level(logging.WARNING):
            telemetry = _load(_recipe("gb300"), cluster).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None and telemetry.cpu_power_exporter is not None
        assert GPU_SKIP_WARNING in caplog.text and "does not exist on this host" in caplog.text
        assert self._telemetry_issues(_recipe("gb300"), cluster) == []

    def test_a_missing_local_nvswitch_image_drops_the_nvswitch_leg(self, caplog):
        cluster = _cluster(default_nvswitch_exporter={"container_image": "/missing/nvswitch.sqsh", "port": 9402})
        with caplog.at_level(logging.WARNING):
            config = _load(_recipe("gb300"), cluster)
        assert config.telemetry_legs() == ["GPU", "CPU"]
        assert NVSWITCH_SKIP_WARNING in caplog.text and "does not exist on this host" in caplog.text
        assert self._telemetry_issues(_recipe("gb300"), cluster) == []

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
        assert all(not [i for i in r.errors if i.field.startswith("telemetry")] for r in results)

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

    def test_a_chmod_after_a_load_is_seen(self, srtslurm, tmp_path, caplog):
        root = _checkout(tmp_path / "tree", cpu_power_exporter=True)
        srtslurm(srtctl_root=str(root))
        assert _load(_recipe("gb300"), _cluster()).telemetry.cpu_power_exporter is not None
        (root / "bin" / "cpu-power-exporter").chmod(0o644)
        with caplog.at_level(logging.WARNING):
            assert _load(_recipe("gb300"), _cluster()).telemetry.cpu_power_exporter is None
        assert "present but not executable" in caplog.text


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
