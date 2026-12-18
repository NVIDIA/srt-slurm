# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from srtctl.backends import AtomBackend
from srtctl.benchmarks import SHARED_BENCHMARK_FIELDS
from srtctl.cli import submit as submit_cli
from srtctl.cli.docs_gen import DOCS_DIR, stale_generated, write_generated
from srtctl.core.config import (
    LEGACY_SECTION_KEYS,
    LEGACY_TOP_LEVEL_KEYS,
    legacy_keys_present,
    resolve_config_with_defaults,
)
from srtctl.core.migrate import migrate_recipe_text
from srtctl.core.schema import (
    ClusterConfig,
    CpuPowerExporterConfig,
    DynamoConfig,
    ModelConfig,
    ObservabilityConfig,
    ProfilingPhaseConfig,
    ResourceConfig,
    SrtConfig,
    SweepConfig,
    TelemetryConfig,
)
from srtctl.core.schema_docs import (
    BACKEND_TYPES,
    DEFAULT_OUTPUT,
    INTERNAL_CLASSES,
    INTERNAL_FIELDS,
    INTERNAL_TOP_LEVEL,
    authoring_rows,
    benchmark_types,
    documented_classes,
    field_docs,
    json_schema,
    render_schema_reference,
    resolve_field_path,
    schema_reference_is_current,
)

LEGACY_DOC = Path(__file__).parent.parent / "docs" / "legacy-v1.md"
V1_ENGINES = ("sglang", "trtllm", "vllm", "mocker")


def test_checked_in_schema_reference_is_current() -> None:
    """docs/schema-reference.md must be regenerated whenever the schema changes.

    Fix with: uv run srtctl schema-docs
    """
    assert DEFAULT_OUTPUT.exists(), f"{DEFAULT_OUTPUT} is missing; run `srtctl schema-docs`"
    assert schema_reference_is_current(), (
        f"{DEFAULT_OUTPUT.name} is stale relative to the code; run `srtctl schema-docs` and commit the result"
    )


def test_render_is_deterministic() -> None:
    assert render_schema_reference() == render_schema_reference()


def _section(text: str, heading: str) -> str:
    """The body of one `### Heading` section of a rendered document."""
    start = text.index(f"\n### {heading}\n")
    rest = text[start + 1 :]
    end = rest.find("\n### ", 1)
    return rest if end == -1 else rest[:end]


def test_schema_reference_documents_only_the_recipe_layout() -> None:
    text = render_schema_reference()
    recipe_table = text[text.index("## Recipe\n") : text.index("## Authoring surface")]
    for key in INTERNAL_TOP_LEVEL:
        assert f"| `{key}` |" not in recipe_table, f"internal top-level key {key} leaked into schema-reference.md"
    for cls, keys in INTERNAL_FIELDS.items():
        section = _section(text, cls.__name__)
        for key in keys:
            assert f"| `{key}` |" not in section, f"internal key {cls.__name__}.{key} leaked into schema-reference.md"
    for cls in INTERNAL_CLASSES:
        assert f"### {cls.__name__}" not in text, f"internal class {cls.__name__} leaked into schema-reference.md"
    for needle in (
        "## Authoring surface",
        "### engine",
        "### roles",
        "### placement",
        "`colocate`",
        "## Engine types",
        "`engine.type: atom`",
        "`engine.type: sglang`",
        "## Cluster config",
        "[legacy-v1.md](legacy-v1.md)",
        "| `top_of_tree` |",  # still a recipe key: no dynamo.source equivalent
    ):
        assert needle in text, needle
    assert "`backend.type:" not in text
    assert "## Backend types" not in text
    assert "`sglang_config`" not in text  # per-mode config is internal; roles.<role>.args in a recipe
    assert "| `schema` | one of `2` | required |" in text


def test_internal_fields_are_the_engines_per_mode_fields() -> None:
    """The docs hide exactly the per-mode engine fields a recipe spells under roles.<role>."""
    assert frozenset(LEGACY_TOP_LEVEL_KEYS) == INTERNAL_TOP_LEVEL
    assert set(INTERNAL_FIELDS) == {cls for _, cls in BACKEND_TYPES}
    for _, cls in BACKEND_TYPES:
        assert INTERNAL_FIELDS[cls] <= {row.key for row in field_docs(cls)}
        assert "roles" in INTERNAL_FIELDS[cls]


def test_mooncake_device_mapping_is_documented_as_a_v2_service_option() -> None:
    assert "device_names_by_gpu" in _section(render_schema_reference(), "ServiceConfig")
    assert "device_names_by_gpu" not in LEGACY_DOC.read_text(encoding="utf-8")


def test_legacy_doc_is_static_and_lists_every_rejected_key() -> None:
    """docs/legacy-v1.md is hand-written now; it must still cover every key the gate rejects."""
    text = LEGACY_DOC.read_text(encoding="utf-8")
    assert "GENERATED FILE" not in text
    assert "no longer loads" in text
    for key in LEGACY_TOP_LEVEL_KEYS:
        assert f"| `{key}` (top level) |" in text, key
    for section, keys in LEGACY_SECTION_KEYS.items():
        for key in keys:
            assert f"| `{section}.{key}` |" in text, f"{section}.{key} missing from the mapping table"
    for needle in (
        "## v1 keys and what replaced them",
        "## backend",
        "## infra",
        "srtctl migrate",
        "`dynamo.top_of_tree` is not in this table",
    ):
        assert needle in text, needle
    for type_name, _ in BACKEND_TYPES:
        # Only the engines the v1 layout knew have a backend.type section; atom and tilert arrived with 2.0.
        assert (f"`backend.type: {type_name}`" in text) == (type_name in V1_ENGINES)


V1_EVERYTHING = """
name: legacy-all
model: {path: /m, container: /c.sqsh, precision: bf16}
resources:
  gpu_type: h100
  gpus_per_node: 8
  prefill_nodes: 1
  prefill_workers: 1
  gpus_per_prefill: 4
  prefill_critical: false
  decode_nodes: 0
  decode_workers: 1
  gpus_per_decode: 4
  decode_critical: false
frontend:
  type: dynamo
  orchestrator_placement: head
  dedicated_node: false
dynamo:
  install: true
  version: "0.8.0"
  hash: "abc1234"
  cargo_patches: ['x = 1']
infra:
  etcd_nats_dedicated_node: false
  nats_max_payload_mb: 16
backend:
  type: sglang
  prefill_environment: {A: "1"}
  decode_environment: {B: "2"}
  sglang_config:
    prefill: {tensor-parallel-size: 4}
    decode: {tensor-parallel-size: 4}
  kv_events_config:
    prefill: true
benchmark:
  type: sa-bench
  isl: 128
  osl: 128
  concurrencies: "4"
  client_placement: head
  client_dedicated_node: false
"""


def test_every_rejected_key_is_rewritten_by_migrate_into_something_that_loads() -> None:
    """The loader gate's key list and the migrator are two views of one contract."""
    original = yaml.safe_load(V1_EVERYTHING)
    assert set(legacy_keys_present(original)) >= {"backend", "infra", "resources.prefill_nodes", "dynamo.hash"}
    with pytest.raises(ValueError, match="no `schema:` key"):
        resolve_config_with_defaults(original, None)

    migrated = yaml.safe_load(migrate_recipe_text(V1_EVERYTHING).text)
    assert migrated["schema"] == 2
    assert legacy_keys_present(migrated) == [], legacy_keys_present(migrated)
    assert migrated["roles"]["decode"]["nodes"] == "colocate"
    config = SrtConfig.Schema().load(resolve_config_with_defaults(migrated, None))
    assert config.topology.decode_nodes == 0
    assert config.topology.worker_critical("prefill") is False
    assert config.dynamo.git_rev == "abc1234"
    assert config.dynamo.cargo_patches == ["x = 1"]
    assert config.nats_max_payload_mb == 16
    assert config.backend.get_kv_events_config_for_mode("prefill")

    # A wheel install migrates too (it cannot share a recipe with hash).
    wheel = yaml.safe_load(
        migrate_recipe_text(
            "name: w\nmodel: {path: /m, container: /c, precision: bf16}\ndynamo:\n  wheel: '1.4.0'\n"
        ).text
    )
    assert legacy_keys_present(wheel) == []
    assert wheel["dynamo"] == {"source": {"wheel": "1.4.0"}}


def test_top_level_recipe_keys_are_documented() -> None:
    rows = {row.key for row in field_docs(SrtConfig)}
    for key in (
        "name",
        "model",
        "resources",
        "engine",
        "roles",
        "frontend",
        "benchmark",
        "observability",
        "host_setup",
    ):
        assert key in rows, key


def test_marshmallow_data_key_wins_over_private_attribute_name() -> None:
    rows = {row.key: row for row in field_docs(SrtConfig)}
    assert "schema" in rows
    assert "schema_version" not in rows
    rows = {row.key: row for row in field_docs(ResourceConfig)}
    assert rows["gpus_per_node"].default == "`4`"
    assert rows["gpu_type"].default == "`None`"


def test_required_field_renders_as_required() -> None:
    rows = {row.key: row for row in field_docs(SrtConfig)}
    assert rows["name"].default == "required"


def test_docstring_attributes_become_descriptions() -> None:
    rows = {row.key: row for row in field_docs(ObservabilityConfig)}
    assert "does not gate Dynamo lifecycle tracing" in rows["enabled"].description


def test_field_comments_become_descriptions() -> None:
    rows = {row.key: row for row in field_docs(SrtConfig)}
    assert "Custom setup script" in rows["setup_script"].description


def test_engine_types_and_cluster_config_are_rendered() -> None:
    text = render_schema_reference()
    for heading in (
        "## Recipe",
        "## Engine types",
        "### SGLangBackend",
        "### TRTLLMBackend",
        "### VLLMBackend",
        "### MockerBackend",
        "## Cluster config",
    ):
        assert heading in text, heading
    assert "`engine.type: sglang`" in text
    assert "`default_account`" in text
    assert "<!-- GENERATED FILE" in text


@pytest.fixture
def wide_console(monkeypatch) -> None:
    # main() builds its own rich Console; at 80 columns a long tmp_path wraps mid-phrase or mid-filename.
    monkeypatch.setenv("COLUMNS", "500")


@pytest.mark.usefixtures("wide_console")
def test_cli_check_passes_on_a_fresh_docs_dir(tmp_path: Path, monkeypatch, capsys) -> None:
    write_generated(tmp_path)
    monkeypatch.setattr(sys, "argv", ["srtctl", "schema-docs", "--check", "--docs-dir", str(tmp_path)])
    submit_cli.main()
    assert "up to date" in capsys.readouterr().out


@pytest.mark.usefixtures("wide_console")
def test_cli_check_fails_on_a_stale_file(tmp_path: Path, monkeypatch, capsys) -> None:
    write_generated(tmp_path)
    (tmp_path / "cli-reference.md").write_text("# stale\n")
    monkeypatch.setattr(sys, "argv", ["srtctl", "schema-docs", "--check", "--docs-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exc_info:
        submit_cli.main()
    assert exc_info.value.code == 1
    out = capsys.readouterr().out
    assert "stale" in out and "cli-reference.md" in out


def test_cli_writes_every_generated_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["srtctl", "schema-docs", "--docs-dir", str(tmp_path / "docs")])
    submit_cli.main()
    written = sorted(str(p.relative_to(tmp_path / "docs")) for p in (tmp_path / "docs").rglob("*") if p.is_file())
    assert written == [
        "cli-reference.md",
        "schema-reference.md",
        "schema/cluster.schema.json",
        "schema/recipe.schema.json",
    ]
    assert (tmp_path / "docs" / "schema-reference.md").read_text() == render_schema_reference()


def test_checked_in_generated_docs_are_current() -> None:
    """docs/schema/*.schema.json and docs/cli-reference.md are regenerated with the code. Fix: uv run srtctl schema-docs"""
    assert stale_generated() == []


def test_published_recipe_schema_is_the_json_schema() -> None:
    published = json.loads((DOCS_DIR / "schema" / "recipe.schema.json").read_text())
    assert published == json_schema(SrtConfig)


def test_every_authoring_field_has_a_description() -> None:
    """Agents read these rows (and `srtctl schema`, and MCP explain_field) instead of the prose.

    Fix by adding a `#` comment directly above the field, a trailing comment, or an `Attributes:` entry.
    """
    missing = [
        f"{cls.__name__}.{row.key}"
        for cls in documented_classes()
        for row in authoring_rows(cls)
        if not row.description.strip()
    ]
    assert missing == []


def test_allowed_values_come_from_literals_and_validators() -> None:
    def values(cls: type, key: str) -> tuple:
        return next(row.allowed_values for row in authoring_rows(cls) if row.key == key)

    assert values(SweepConfig, "mode") == ("zip", "grid")
    assert values(ProfilingPhaseConfig, "capture_scope") == ("selected", "all")
    assert values(CpuPowerExporterConfig, "source") == ("auto", "acpi", "dcgm", "rapl")
    assert values(AtomBackend, "mooncake_protocol") == ("rdma", "tcp")
    assert values(DynamoConfig, "request_plane") == DynamoConfig._VALID_REQUEST_PLANES
    assert values(SrtConfig, "schema") == (2,)
    assert values(ModelConfig, "path") == ()


def test_an_in_memory_origin_is_not_a_documented_value() -> None:
    # nvidia_default_pending lives only between injection and decide_power_default; a file spelling it is rejected.
    row = next(row for row in field_docs(TelemetryConfig) if row.key == "origin")
    assert row.allowed_values == ("recipe", "nvidia_default")
    assert "nvidia_default_pending" not in row.type_label + row.description
    origin = json_schema(SrtConfig)["$defs"]["TelemetryConfig"]["properties"]["origin"]
    assert origin["enum"] == ["recipe", "nvidia_default"]
    assert "nvidia_default_pending" not in resolve_field_path("telemetry.origin")["leaf"]["allowed_values"]


def test_attribute_docstring_becomes_description() -> None:
    row = next(row for row in field_docs(CpuPowerExporterConfig) if row.key == "source")
    assert row.description.startswith("Power reading back-end")


def test_benchmark_types_table_matches_the_registry() -> None:
    from srtctl.benchmarks import list_benchmarks
    from srtctl.benchmarks.base import benchmark_config_fields

    rows = {name: own for name, _, own in benchmark_types()}
    assert set(rows) == set(list_benchmarks()) | {"manual"}
    for name, own in rows.items():
        assert set(own) | SHARED_BENCHMARK_FIELDS == benchmark_config_fields(name)
    text = render_schema_reference()
    assert "#### Benchmark types" in text
    assert "| `sa-bench` |" in text


def _example_documents() -> list[tuple[Path, dict]]:
    root = Path(__file__).parent.parent / "examples"
    return [(path, yaml.safe_load(path.read_text())) for path in sorted(root.rglob("*.yaml"))]


def test_json_schema_accepts_every_example() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(json_schema(SrtConfig))
    jsonschema.Draft202012Validator.check_schema(validator.schema)
    failures = {
        str(path): [error.message for error in validator.iter_errors(doc)]
        for path, doc in _example_documents()
        if not validator.is_valid(doc)
    }
    assert failures == {}


def test_json_schema_rejects_what_the_loader_rejects() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(json_schema(SrtConfig))
    base = {
        "schema": 2,
        "name": "t",
        "model": {"path": "/m", "container": "/c.sqsh", "precision": "bf16"},
        "resources": {"gpu_type": "h100"},
        "engine": "sglang",
        "roles": {"agg": {"nodes": 1}},
    }
    assert validator.is_valid(base)
    assert not validator.is_valid({**base, "bogus": 1})
    assert not validator.is_valid({**base, "model": {**base["model"], "bogus": 1}})
    assert not validator.is_valid({**base, "dynamo": {"request_plane": "udp"}})
    assert not validator.is_valid({**base, "engine": "nope"})
    assert not validator.is_valid({key: value for key, value in base.items() if key != "name"})
    assert validator.is_valid({**base, "engine": {"type": "vllm", "connector": "nixl"}})
    assert validator.is_valid({"schema": 2, "base": {k: v for k, v in base.items() if k != "schema"}, "override_x": {}})


def test_cluster_json_schema_describes_srtslurm_yaml() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json_schema(ClusterConfig)
    validator = jsonschema.Draft202012Validator(schema)
    assert "default_account" in schema["properties"]
    assert schema["properties"]["default_account"]["description"]
    assert validator.is_valid({"default_account": "a", "containers": {"sglang": "/c.sqsh"}})
    assert not validator.is_valid({"default_acount": "a"})


def test_resolve_field_path_walks_maps_lists_and_engines() -> None:
    assert resolve_field_path("roles.decode.nodes")["leaf"]["defined_in"] == "RoleConfig"
    assert resolve_field_path("services[0].readiness.http.port")["leaf"]["defined_in"] == "HttpProbe"
    connector = resolve_field_path("engine.connector")["leaf"]
    assert {"atom", "vllm"} <= set(connector["engine_types"])
    isl = resolve_field_path("benchmark.isl")["leaf"]
    assert "sa-bench" in isl["benchmark_types"]
    missing = resolve_field_path("model.bogus")
    assert missing["leaf"] is None
    assert missing["unresolved"] == "bogus"
    assert "path" in missing["available"]


def test_cli_schema_prints_json_schema(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["srtctl", "schema"])
    submit_cli.main()
    schema = json.loads(capsys.readouterr().out)
    assert schema["$defs"]["Recipe"]["properties"]["name"]["description"]


def test_cli_schema_writes_cluster_schema(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "srtslurm.schema.json"
    monkeypatch.setattr(sys, "argv", ["srtctl", "schema", "--cluster", "--output", str(output)])
    submit_cli.main()
    assert json.loads(output.read_text()) == json_schema(ClusterConfig)
