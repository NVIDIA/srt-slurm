# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for configuration loading and validation."""

import json
import sys
from pathlib import Path

import pytest

from srtctl.backends import SGLangBackend
from srtctl.core.schema import PlacementConfig, RoleConfig, SrtConfig
from srtctl.ports import (
    KV_EVENTS_PORT_BASE,
    SGLANG_HTTP_PORT_BASE,
    SGLANG_HTTP_PORT_STRIDE,
    SGLANG_NCCL_PORT_BASE,
    VLLM_DATA_PARALLEL_RPC_PORT,
    VLLM_NIXL_PORT_BASE,
)
from srtctl.services import ServiceConfig, ServicePlacementConfig


class TestConfigLoading:
    """Tests for config file loading."""

    TOPOLOGY_EXAMPLE_DIRS = ("examples/sglang", "examples/vllm", "examples/trtllm", "examples/mocker")

    def test_topology_examples_load_as_plain_configs(self):
        """Every topology example is a plain (non-sweep, non-override) config that loads."""
        config_files = sorted(
            path for example_dir in self.TOPOLOGY_EXAMPLE_DIRS for path in Path(example_dir).rglob("*.yaml")
        )
        if not config_files:
            pytest.fail(f"No topology examples found under {self.TOPOLOGY_EXAMPLE_DIRS}")

        errors = []
        for config_path in config_files:
            try:
                config = SrtConfig.from_yaml(config_path)
                assert config.name is not None
                assert config.model is not None
                assert config.resources is not None
                assert config.backend is not None
            except Exception as e:  # noqa: BLE001
                errors.append(f"{config_path}: {e}")

        if errors:
            pytest.fail("Failed to load topology examples:\n" + "\n".join(errors))

    def test_every_example_validates(self):
        """validate_config_file accepts every file under examples/, including sweep and override files."""
        from srtctl.core.config import validate_config_file

        example_files = sorted(Path("examples").rglob("*.yaml"))
        if not example_files:
            pytest.fail("No examples found under examples/")

        errors = [error for path in example_files for error in validate_config_file(path)]
        if errors:
            pytest.fail("Example validation errors:\n" + "\n".join(errors))

    def test_examples_cover_the_frontend_matrix(self):
        """The matrix documented in examples/README.md is present on disk."""
        expected = {
            "examples/sglang/dynamo-agg.yaml",
            "examples/sglang/dynamo-disagg.yaml",
            "examples/sglang/sglang-router-agg.yaml",
            "examples/sglang/sglang-router-disagg.yaml",
            "examples/vllm/dynamo-agg.yaml",
            "examples/vllm/dynamo-disagg.yaml",
            "examples/vllm/vllm-router-agg.yaml",
            "examples/vllm/vllm-router-disagg.yaml",
            "examples/vllm/vllm-router-moriio-disagg.yaml",
            "examples/vllm/vllm-router-mooncake-disagg.yaml",
            "examples/vllm/vllm-direct-agg.yaml",
            "examples/trtllm/dynamo-agg.yaml",
            "examples/trtllm/dynamo-disagg.yaml",
            "examples/trtllm/trtllm-serve-agg.yaml",
            "examples/trtllm/trtllm-serve-disagg.yaml",
            "examples/mocker/dynamo-agg.yaml",
            "examples/features/sweep.yaml",
            "examples/features/override.yaml",
            "examples/features/profiling.yaml",
        }
        present = {str(p) for p in Path("examples").rglob("*.yaml")}
        missing = expected - present
        assert not missing, f"Missing examples: {sorted(missing)}"

    def test_cpu_power_test_recipe_loads(self):
        """configs/cpu-power-test.yaml lives outside recipes/, so the recipes/**/*.yaml glob
        above never exercises it. configs/ also holds non-recipe files (shell scripts, JSON,
        patches), so widening that glob to configs/*.yaml isn't safe -- load this one
        explicitly instead, and assert it actually parses (unlike the loop above, which only
        logs failures)."""
        config = SrtConfig.from_yaml(Path("configs/cpu-power-test.yaml"))

        assert config.telemetry.enabled is True
        assert config.telemetry.cpu_power_exporter is not None
        assert config.telemetry.cpu_power_exporter.port == 9405
        assert config.telemetry.cpu_power_exporter.source == "acpi"


class TestClusterConfigGitHttpVersion:
    """srtslurm.yaml is schema-validated, and a failure there silently drops
    every cluster default (model_paths, containers, etc.) -- so a new key
    has to be declared in ClusterConfig, not just read via
    get_srtslurm_setting(). See TestHostSetup.test_cluster_schema_accepts_the_key
    for the same lesson applied to an earlier field."""

    def test_cluster_schema_accepts_the_key(self):
        from srtctl.core.schema import ClusterConfig

        loaded = ClusterConfig.Schema().load({"git_http_version": "HTTP/1.1"})
        assert loaded.git_http_version == "HTTP/1.1"

    def test_unset_defaults_to_none(self):
        from srtctl.core.schema import ClusterConfig

        loaded = ClusterConfig.Schema().load({})
        assert loaded.git_http_version is None


class TestSrtConfigStructure:
    """Tests for SrtConfig dataclass structure."""

    def test_topology_disaggregated(self):
        """A prefill or decode role makes the deployment disaggregated; agg alone is aggregated."""
        from srtctl.core.schema import RoleConfig, Topology

        disagg = Topology(roles={"prefill": RoleConfig(nodes=1), "decode": RoleConfig(nodes=2)}, gpus_per_node=8)
        assert disagg.is_disaggregated is True
        assert disagg.total_nodes == 3

        agg = Topology(roles={"agg": RoleConfig(nodes=2)}, gpus_per_node=8)
        assert agg.is_disaggregated is False
        assert agg.total_nodes == 2

    def test_colocated_decode_inherits_tp_from_prefill(self):
        """When decode colocates without an explicit gpus, gpus_per_decode inherits from prefill."""
        from srtctl.core.schema import RoleConfig, Topology

        # 6 prefill + 2 decode on 2 nodes, sharing
        config = Topology(
            roles={"prefill": RoleConfig(nodes=2, workers=6), "decode": RoleConfig(nodes="colocate", workers=2)},
            gpus_per_node=8,
        )

        assert config.gpus_per_prefill == 2  # (2*8)/6 = 2
        assert config.gpus_per_decode == 2  # inherits from prefill

        # Total GPUs should fit
        total_needed = config.num_prefill * config.gpus_per_prefill + config.num_decode * config.gpus_per_decode
        total_available = config.total_nodes * config.gpus_per_node
        assert total_needed <= total_available


class TestIdentityConfig:
    """Tests for the identity block (virtual identity for runtime verification)."""

    def test_defaults_to_empty(self):
        """IdentityConfig has empty defaults."""
        from srtctl.core.schema import IdentityConfig

        config = IdentityConfig()
        assert config.model.repo is None
        assert config.model.revision is None
        assert config.frameworks == {}

    def test_with_values(self):
        """IdentityConfig stores model and framework info."""
        from srtctl.core.schema import IdentityConfig, IdentityModelConfig

        config = IdentityConfig(
            model=IdentityModelConfig(repo="nvidia/Kimi-K2.5-NVFP4", revision="abc123"),
            frameworks={"dynamo": "1.0.0", "tensorrt_llm": "1.3.0rc9"},
        )
        assert config.model.repo == "nvidia/Kimi-K2.5-NVFP4"
        assert config.model.revision == "abc123"
        assert config.frameworks["dynamo"] == "1.0.0"
        assert config.frameworks["tensorrt_llm"] == "1.3.0rc9"

    def test_marshmallow_roundtrip(self):
        """Schema dump/load preserves identity fields."""
        from srtctl.core.schema import IdentityConfig, IdentityModelConfig

        original = IdentityConfig(
            model=IdentityModelConfig(repo="nvidia/Kimi-K2.5-NVFP4", revision="abc123"),
            frameworks={"dynamo": "1.0.0"},
        )
        schema = IdentityConfig.Schema()
        dumped = schema.dump(original)
        loaded = schema.load(dumped)
        assert loaded.model.repo == "nvidia/Kimi-K2.5-NVFP4"
        assert loaded.frameworks["dynamo"] == "1.0.0"

    def test_model_config_is_clean(self):
        """ModelConfig has no virtual identity fields (moved to IdentityConfig)."""
        from srtctl.core.schema import ModelConfig

        config = ModelConfig(path="/model", container="/c.sqsh", precision="fp8")
        assert not hasattr(config, "name")
        assert not hasattr(config, "container_image")
        assert not hasattr(config, "container_digest")


class TestDynamoConfig:
    """Tests for DynamoConfig."""

    def test_default_version(self):
        """Default is version 1.7.0."""

        from srtctl.core.schema import DynamoConfig

        config = DynamoConfig()
        assert config.pypi_version == "1.7.0"
        assert config.git_rev is None
        assert config.top_of_tree is False
        assert config.wheel_version is None
        assert not config.needs_source_install

    def test_version_install_command(self):
        """Version config generates pip install command."""

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        config = DynamoConfig(source=DynamoSourceConfig(pypi="0.8.0"))
        cmd = config.get_install_commands()
        assert "pip install" in cmd
        assert "ai-dynamo-runtime==0.8.0" in cmd
        assert "ai-dynamo==0.8.0" in cmd

    def test_wheel_install_command(self):
        """Wheel config installs ai-dynamo plus runtime without source build."""

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        config = DynamoConfig(source=DynamoSourceConfig(wheel="1.2.0.dev20260426"))
        cmd = config.get_install_commands()

        assert config.pypi_version is None
        assert config.needs_source_install is False
        assert "/srtctl-runtime/dynamo_wheels.py" in cmd
        assert "ai_dynamo-1.2.0.dev20260426-py3-none-any.whl" in cmd
        assert "install-ai-dynamo.sh" not in cmd
        assert "--find-links" not in cmd
        assert "configs/wheels" not in cmd
        assert "--extra-index-url" not in cmd
        assert "maturin" not in cmd
        assert "git clone" not in cmd

    def test_install_command_serialized_with_flock(self):
        """Install command is wrapped in a per-environment flock + sentinel.

        With --ntasks-per-node > 1 (e.g. TRTLLM), co-located tasks race
        concurrent pip installs into the shared container site-packages. The
        wrapper serializes them and lets tasks after the first skip. The lock
        is anchored in the Python env (sys.prefix), NOT /tmp, so co-located
        containers with a bind-mounted /tmp don't collide.
        """

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        for config in (
            DynamoConfig(source=DynamoSourceConfig(pypi="0.8.0")),
            DynamoConfig(source=DynamoSourceConfig(wheel="1.2.0.dev20260426")),
        ):
            cmd = config.get_install_commands()
            # Lock dir resolved from the active Python env, not /tmp.
            assert "sys.prefix" in cmd
            assert "/tmp/srtctl_dynamo_install" not in cmd
            # FD 200 node-local; the hash source install nests flock -x 201 on
            # the /configs cache lock; distinct FDs keep the locks independent.
            assert "flock -x 200" in cmd
            assert "$DYN_LOCK_DIR/.srtctl_dynamo_install.lock" in cmd
            assert "$DYN_LOCK_DIR/.srtctl_dynamo_install.complete" in cmd
            # Sentinel short-circuits repeat installs; touched on success.
            assert 'touch "$DYN_LOCK_DIR/.srtctl_dynamo_install.complete"' in cmd
            assert '200>"$DYN_LOCK_DIR/.srtctl_dynamo_install.lock"' in cmd

    def test_hash_install_command(self):
        """Hash config generates a cache-aware source-install command.

        The bash should: (1) check the /configs cache, (2) clone+build under
        flock if cold, (3) install from the cache regardless. Cache is keyed
        by hash so bumping the hash forces a rebuild.
        """

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        config = DynamoConfig(source=DynamoSourceConfig(rev="abc123"))
        assert config.pypi_version is None
        assert config.needs_source_install
        cmd = config.get_install_commands()

        # Cache lookup + flock-protected cold build
        assert "/configs/dynamo-wheels/abc123" in cmd
        assert "/configs/dynamo-wheels/abc123/.complete" in cmd
        assert "flock -x 201" in cmd
        assert "/configs/dynamo-wheels/.abc123.lock" in cmd

        # Cold-cache build still does git clone + checkout + maturin build
        assert "git clone" in cmd
        assert "git checkout abc123" in cmd
        assert "maturin build" in cmd
        assert "protobuf-compiler" in cmd

        # maturin must be force-reinstalled — a plain install no-ops on images
        # shipping the module without a console script (see schema.py).
        assert "--force-reinstall --quiet maturin" in cmd

        # Cache populate: wheel + tarball + sentinel
        assert "ai_dynamo_runtime*.whl" in cmd
        assert "dynamo-src.tar.gz" in cmd
        assert "touch /configs/dynamo-wheels/abc123/.complete" in cmd

        # Final install from cache
        assert (
            "pip install --break-system-packages --force-reinstall /configs/dynamo-wheels/abc123/ai_dynamo_runtime-*.whl"
            in cmd
        )
        assert "tar -xzf /configs/dynamo-wheels/abc123/dynamo-src.tar.gz" in cmd
        assert "pip install --break-system-packages -e /tmp/dynamo-src/dynamo" in cmd

    def test_hash_with_cargo_patches(self):
        """cargo_patches replace a crate's dependency declaration tree-wide + namespace cache.

        Used to build a crate (e.g. dynamo-tokenizers) from an unmerged branch: the
        crate's `<crate> = ...` line is replaced across every Cargo.toml with the given
        git-source spec after checkout, before maturin build. Source-replacement (not
        [patch.crates-io]) so it works despite exact version pins + a committed Cargo.lock.
        The cache key is suffixed with a digest so an overridden build never reuses/poisons
        the plain build of the same hash.
        """

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        patch = 'dynamo-tokenizers = { git = "https://github.com/ai-dynamo/frontend-crates", branch = "feat" }'
        config = DynamoConfig(source=DynamoSourceConfig(rev="abc123", patches=[patch]))
        assert config.needs_source_install
        cmd = config.get_install_commands()

        # Cache is namespaced so overridden != plain build of the same hash.
        assert "/configs/dynamo-wheels/abc123-patch-" in cmd
        assert "/configs/dynamo-wheels/abc123/.complete" not in cmd

        # The crate declaration is replaced tree-wide via sed after checkout, before build.
        assert "find . -name Cargo.toml -exec sed -i -E" in cmd
        assert "s|^dynamo-tokenizers[[:space:]]*=.*|" in cmd
        assert patch in cmd
        assert cmd.index("git checkout abc123") < cmd.index("s|^dynamo-tokenizers") < cmd.index("maturin build")

    def test_cargo_patches_require_hash(self):
        """cargo_patches without a source build (hash) is rejected."""
        from marshmallow import ValidationError

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        with pytest.raises(ValidationError, match="only apply to a git source"):
            DynamoConfig(source=DynamoSourceConfig(wheel="1.2.0.dev20260426", patches=["x = 1"]))

    def test_top_of_tree_install_command(self):
        """Top-of-tree config generates source install without checkout."""

        from srtctl.core.schema import DynamoConfig

        config = DynamoConfig(top_of_tree=True)
        assert config.pypi_version is None
        assert config.needs_source_install
        cmd = config.get_install_commands()
        assert "git clone" in cmd
        assert "git checkout" not in cmd
        assert "maturin build" in cmd
        assert "if [ -d /sgl-workspace ]" in cmd
        assert "/tmp/dynamo_build" in cmd
        assert "--break-system-packages" in cmd
        assert "--force-reinstall" in cmd

        # Both branches (sglang + portable) must force-reinstall maturin — the
        # portable branch previously used a guarded plain install that no-ops on
        # images shipping maturin without a console script.
        sglang_branch, portable_branch = config._build_install_commands().split("else", 1)
        assert "--force-reinstall --quiet maturin" in sglang_branch
        assert "--force-reinstall --quiet maturin" in portable_branch

    def test_hash_and_top_of_tree_not_allowed(self):
        """Cannot specify both hash and top_of_tree."""

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        with pytest.raises(ValueError, match="top_of_tree cannot be combined with dynamo.source"):
            DynamoConfig(source=DynamoSourceConfig(rev="abc123"), top_of_tree=True)

    def test_hash_and_wheel_not_allowed(self):
        """Cannot specify both hash and wheel."""
        from marshmallow import ValidationError

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        with pytest.raises(ValidationError, match="exactly one of"):
            DynamoConfig(source=DynamoSourceConfig(rev="abc123", wheel="1.2.0.dev20260426"))

    def test_wheel_filename_not_allowed(self):
        """Wheel config takes a package version, not an artifact filename."""
        from marshmallow import ValidationError

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        with pytest.raises(ValidationError, match="package version"):
            DynamoConfig(source=DynamoSourceConfig(wheel="ai_dynamo-1.2.0.dev20260426-py3-none-any.whl"))

    def test_wheel_version_required(self):
        """Wheel config must provide an exact package version."""
        from marshmallow import ValidationError

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        with pytest.raises(ValidationError, match="exactly one of"):
            DynamoConfig(source=DynamoSourceConfig(wheel=""))

    def test_wheel_environment_from_version(self):
        """Wheel version is converted to setup/prefetch environment."""

        from srtctl.core.schema import DynamoConfig, DynamoSourceConfig

        config = DynamoConfig(source=DynamoSourceConfig(wheel="1.2.0.dev20260426"))

        assert config.wheel_version == "1.2.0.dev20260426"
        assert config.wheel_name == "ai_dynamo-1.2.0.dev20260426-py3-none-any.whl"
        assert config.get_wheel_environment() == {
            "DYNAMO_VERSION": "1.2.0.dev20260426",
            "DYNAMO_WHEEL_NAME": "ai_dynamo-1.2.0.dev20260426-py3-none-any.whl",
        }

    def test_request_plane_default_tcp(self):
        """Default request_plane is 'tcp'."""

        from srtctl.core.schema import DynamoConfig

        config = DynamoConfig()
        assert config.request_plane == "tcp"

    def test_request_plane_override_default_to_nats(self):
        """request_plane='nats' overrides the TCP default."""

        from srtctl.core.schema import DynamoConfig

        config = DynamoConfig(request_plane="nats")
        assert config.request_plane == "nats"

    def test_request_plane_tcp(self):
        """request_plane='tcp' is accepted."""

        from srtctl.core.schema import DynamoConfig

        config = DynamoConfig(request_plane="tcp")
        assert config.request_plane == "tcp"

    def test_request_plane_http(self):
        """request_plane='http' is accepted."""

        from srtctl.core.schema import DynamoConfig

        config = DynamoConfig(request_plane="http")
        assert config.request_plane == "http"

    def test_request_plane_invalid(self):
        """Invalid request_plane raises ValueError."""

        from srtctl.core.schema import DynamoConfig

        with pytest.raises(ValueError, match="Invalid request_plane"):
            DynamoConfig(request_plane="grpc")

    def test_event_plane_default_none(self):
        """Default event_plane is None (follow the image default)."""

        from srtctl.core.schema import DynamoConfig

        config = DynamoConfig()
        assert config.event_plane is None

    def test_event_plane_zmq(self):
        """event_plane='zmq' is accepted."""

        from srtctl.core.schema import DynamoConfig

        config = DynamoConfig(event_plane="zmq")
        assert config.event_plane == "zmq"

    def test_event_plane_nats(self):
        """event_plane='nats' is accepted."""

        from srtctl.core.schema import DynamoConfig

        config = DynamoConfig(event_plane="nats")
        assert config.event_plane == "nats"

    def test_event_plane_invalid(self):
        """Invalid event_plane raises ValueError."""

        from srtctl.core.schema import DynamoConfig

        with pytest.raises(ValueError, match="Invalid event_plane"):
            DynamoConfig(event_plane="kafka")


class TestSidecarValidation:
    """Configuration contract for wheel-provided backend sidecars."""

    @staticmethod
    def _config(*, frontend_type: str = "dynamo", backend=None, gpus_per_node: int = 1, agg_args: dict | None = None):
        from srtctl.core.schema import (
            DynamoConfig,
            DynamoSourceConfig,
            FrontendConfig,
            ModelConfig,
            ResourceConfig,
            RoleConfig,
        )

        return SrtConfig(
            name="sidecar",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp16"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=gpus_per_node),
            roles={"agg": RoleConfig(nodes=1, workers=1, args=agg_args or {})},
            frontend=FrontendConfig(type=frontend_type),
            engine=backend or SGLangBackend(),
            dynamo=DynamoConfig(source=DynamoSourceConfig(wheel="1.5.0.dev20260828"), sidecar=True),
        )

    def test_wheel_backed_sidecar_is_valid(self) -> None:
        config = self._config()

        assert config.dynamo.sidecar is True
        assert config.dynamo.wheel_version == "1.5.0.dev20260828"

    def test_sidecar_requires_dynamo_frontend(self) -> None:
        from marshmallow import ValidationError

        with pytest.raises(ValidationError, match="dynamo.sidecar: true requires frontend.type: dynamo"):
            self._config(frontend_type="sglang-router")

    def test_sidecar_rejects_unsupported_backend(self) -> None:
        from marshmallow import ValidationError

        from srtctl.backends import MockerBackend

        with pytest.raises(ValidationError, match="supports sglang, vllm, and trtllm backends only"):
            self._config(backend=MockerBackend())

    @pytest.mark.parametrize("dp_size", [1, 4])
    def test_vllm_sidecar_rejects_per_gpu(self, dp_size: int) -> None:
        """Reject a misleading launch layout before submission, even without DP."""
        from marshmallow import ValidationError

        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(dp_launch_mode="per_gpu")
        with pytest.raises(ValidationError, match="sidecar mode requires engine.dp_launch_mode: per_node"):
            self._config(backend=backend, gpus_per_node=dp_size, agg_args={"data-parallel-size": dp_size})


class TestSGLangBackend:
    """Tests for SGLangBackend."""

    def test_sglang_config_structure(self):
        """Test SGLang config has expected structure."""
        config = SGLangBackend()

        assert config.type == "sglang"
        assert config.roles == {}
        assert config.get_environment_for_mode("prefill") == {}
        assert config.get_config_for_mode("prefill") == {}

    def test_get_environment_for_mode(self):
        """Test environment variable retrieval per mode."""
        config = SGLangBackend(
            roles={"prefill": RoleConfig(env={"PREFILL_VAR": "1"}), "decode": RoleConfig(env={"DECODE_VAR": "1"})}
        )

        assert config.get_environment_for_mode("prefill") == {"PREFILL_VAR": "1"}
        assert config.get_environment_for_mode("decode") == {"DECODE_VAR": "1"}
        assert config.get_environment_for_mode("agg") == {}

    def test_kv_events_config_global_bool(self):
        """Test kv_events_config=True enables prefill+decode+aggregated with defaults."""
        config = SGLangBackend(
            roles={
                "prefill": RoleConfig(kv_events=True),
                "decode": RoleConfig(kv_events=True),
                "agg": RoleConfig(kv_events=True),
            }
        )

        assert config.get_kv_events_config_for_mode("prefill") == {
            "publisher": "zmq",
            "topic": "kv-events",
        }
        assert config.get_kv_events_config_for_mode("decode") == {
            "publisher": "zmq",
            "topic": "kv-events",
        }
        assert config.get_kv_events_config_for_mode("agg") == {
            "publisher": "zmq",
            "topic": "kv-events",
        }

    def test_kv_events_config_per_mode(self):
        """Test kv_events_config per-mode control."""
        config = SGLangBackend(roles={"prefill": RoleConfig(kv_events=True)})

        assert config.get_kv_events_config_for_mode("prefill") == {
            "publisher": "zmq",
            "topic": "kv-events",
        }
        assert config.get_kv_events_config_for_mode("decode") is None
        assert config.get_kv_events_config_for_mode("agg") is None

    def test_kv_events_config_custom_settings(self):
        """Test kv_events_config with custom publisher/topic."""
        config = SGLangBackend(
            roles={
                "prefill": RoleConfig(kv_events={"topic": "prefill-events"}),
                "decode": RoleConfig(kv_events={"publisher": "custom", "topic": "decode-events"}),
            }
        )

        prefill_cfg = config.get_kv_events_config_for_mode("prefill")
        assert prefill_cfg["publisher"] == "zmq"  # default
        assert prefill_cfg["topic"] == "prefill-events"

        decode_cfg = config.get_kv_events_config_for_mode("decode")
        assert decode_cfg["publisher"] == "custom"
        assert decode_cfg["topic"] == "decode-events"

    def test_kv_events_config_aggregated(self):
        """Test kv_events_config with aggregated key."""
        config = SGLangBackend(roles={"agg": RoleConfig(kv_events=True)})

        assert config.get_kv_events_config_for_mode("agg") == {
            "publisher": "zmq",
            "topic": "kv-events",
        }
        assert config.get_kv_events_config_for_mode("prefill") is None
        assert config.get_kv_events_config_for_mode("decode") is None

    def test_kv_events_config_disabled(self):
        """Test kv_events_config disabled by default."""
        config = SGLangBackend()

        assert config.get_kv_events_config_for_mode("prefill") is None
        assert config.get_kv_events_config_for_mode("decode") is None
        assert config.get_kv_events_config_for_mode("agg") is None

    def test_grpc_mode_disabled_by_default(self):
        """Test gRPC mode is disabled by default."""
        config = SGLangBackend()

        assert config.is_grpc_mode("prefill") is False
        assert config.is_grpc_mode("decode") is False
        assert config.is_grpc_mode("agg") is False

    def test_grpc_mode_enabled_per_mode(self):
        """Test gRPC mode can be enabled per worker mode."""
        config = SGLangBackend(
            roles={
                "prefill": RoleConfig(args={"grpc-mode": True}),
                "decode": RoleConfig(args={"grpc-mode": True}),
                "agg": RoleConfig(args={"grpc-mode": False}),
            }
        )

        assert config.is_grpc_mode("prefill") is True
        assert config.is_grpc_mode("decode") is True
        assert config.is_grpc_mode("agg") is False

    def test_worker_command_passes_the_allocated_nccl_port(self):
        """Each SGLang server gets its own rendezvous port from the allocator; co-located servers never share one."""
        from unittest.mock import MagicMock, patch

        from srtctl.core.topology import Endpoint, NodePortAllocator

        backend = SGLangBackend()
        endpoints = [
            Endpoint(mode="agg", index=index, nodes=("node0",), gpu_indices=frozenset({index}), gpus_per_node=8)
            for index in range(2)
        ]
        processes = backend.endpoints_to_processes(endpoints, port_allocator=NodePortAllocator())
        assert [process.nccl_port for process in processes] == [SGLANG_NCCL_PORT_BASE, SGLANG_NCCL_PORT_BASE + 1]

        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.network_interface = "management0"
        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1") as resolve_ip:
            command = backend.build_worker_command(processes[1], [processes[1]], runtime)

        resolve_ip.assert_called_once_with("node0", "management0")
        assert command[command.index("--nccl-port") + 1] == str(SGLANG_NCCL_PORT_BASE + 1)


class TestServedModelName:
    """Tests for served_model_name property extraction from backend configs."""

    def test_vllm_served_model_name_extracted_from_config(self):
        """Test vLLM extracts served_model_name from config instead of using path basename.

        This was a bug where vLLM backend didn't implement get_served_model_name(),
        causing the benchmark to use the model path basename (e.g., "hf-d47b0d4-nim-bf16")
        instead of the configured name (e.g., "Qwen/Qwen3-32B").
        """
        from srtctl.backends import VLLMBackend
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/models/hf-d47b0d4-nim-bf16", container="/container.sqsh", precision="bf16"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1, workers=1, args={"served-model-name": "Qwen/Qwen3-32B"})},
            engine=VLLMBackend(),
        )

        # Should use configured name, not path basename
        assert config.served_model_name == "Qwen/Qwen3-32B"

    def test_vllm_served_model_name_fallback_to_path(self):
        """Test vLLM falls back to model path basename when not configured."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/models/Qwen/Qwen3-32B", container="/container.sqsh", precision="bf16"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1, workers=1)},
            engine=VLLMBackend(),  # No vllm_config
        )

        assert config.served_model_name == "Qwen3-32B"


class TestFrontendConfig:
    """Tests for FrontendConfig."""

    def test_frontend_defaults(self):
        """Test frontend config defaults."""
        from srtctl.core.schema import FrontendConfig

        frontend = FrontendConfig()

        assert frontend.type == "dynamo"
        assert frontend.enable_multiple_frontends is True
        assert frontend.nginx_container == "nginx:1.27.4"
        assert frontend.router_policy_config is None
        assert frontend.args is None
        assert frontend.env is None

    def test_frontend_router_policy_config_deserializes(self):
        """The inline Dynamo router policy document is retained whole, every section."""
        from srtctl.core.schema import SrtConfig

        router_policy_config = {
            "worker_selection": {
                "prefill": {"type": "dynamo-two-tier-cost-fn", "parameters": {"cache_threshold": 0.0}},
                "decode": "default",
            },
            "default_policy_class": "standard",
            "policy_classes": [{"name": "standard", "quantum": 200, "slo_ttft_ms": 3000}],
            "router": {"router_ttl_secs": 120},
        }
        config = SrtConfig.Schema().load(
            {
                "name": "test",
                "model": {"path": "/model", "container": "/container.sqsh", "precision": "fp8"},
                "resources": {"gpu_type": "h100", "gpus_per_node": 8},
                "roles": {"agg": {"nodes": 1}},
                "frontend": {"type": "dynamo", "router_policy_config": router_policy_config},
            }
        )

        assert config.frontend.router_policy_config == router_policy_config

    def test_frontend_router_policy_config_accepts_a_path(self):
        """A string is a path to the policy file; a blank one is rejected."""
        from marshmallow import ValidationError

        from srtctl.core.schema import SrtConfig

        raw = {
            "name": "test",
            "model": {"path": "/model", "container": "/container.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
            "frontend": {"type": "dynamo", "router_policy_config": "router-policies/two-tier.yaml"},
        }
        assert SrtConfig.Schema().load(raw).frontend.router_policy_config == "router-policies/two-tier.yaml"
        raw["frontend"]["router_policy_config"] = " "
        with pytest.raises(ValidationError, match="non-empty path or a mapping"):
            SrtConfig.Schema().load(raw)

    @pytest.mark.parametrize(
        ("frontend", "environment"),
        [
            ({"type": "sglang", "router_policy_config": {"worker_selection": {"prefill": "default"}}}, None),
            (
                {
                    "type": "dynamo",
                    "router_policy_config": {"worker_selection": {"prefill": "default"}},
                    "args": {"router-policy-config": "/configs/policy.yaml"},
                },
                None,
            ),
            (
                {
                    "type": "dynamo",
                    "router_policy_config": {"worker_selection": {"prefill": "default"}},
                    "env": {"DYN_ROUTER_POLICY_CONFIG": "/configs/policy.yaml"},
                },
                None,
            ),
            (
                {"type": "dynamo", "router_policy_config": {"worker_selection": {"prefill": "default"}}},
                {"DYN_ROUTER_POLICY_CONFIG": "/configs/policy.yaml"},
            ),
        ],
    )
    def test_frontend_router_policy_config_rejects_ambiguous_configuration(self, frontend, environment):
        """Inline policy config must target Dynamo and be its only policy source."""
        from marshmallow import ValidationError

        from srtctl.core.schema import SrtConfig

        with pytest.raises(ValidationError, match="frontend.router_policy_config"):
            raw_config = {
                "name": "test",
                "model": {"path": "/model", "container": "/container.sqsh", "precision": "fp8"},
                "resources": {"gpu_type": "h100", "gpus_per_node": 8},
                "roles": {"agg": {"nodes": 1}},
                "frontend": frontend,
            }
            if environment is not None:
                raw_config["environment"] = environment
            SrtConfig.Schema().load(raw_config)

    def test_frontend_sglang_type(self):
        """Test sglang frontend config."""
        from srtctl.core.schema import FrontendConfig

        frontend = FrontendConfig(
            type="sglang",
            args={"policy": "round_robin", "verbose": True},
            env={"MY_VAR": "value"},
        )

        assert frontend.type == "sglang"
        assert frontend.args == {"policy": "round_robin", "verbose": True}
        assert frontend.env == {"MY_VAR": "value"}

    def test_nginx_container_alias_resolution(self):
        """Test that nginx_container can be resolved from cluster containers."""
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "sglang", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
            "frontend": {"nginx_container": "nginx"},
        }

        cluster_config = {
            "containers": {
                "sglang": "/path/to/sglang.sqsh",
                "nginx": "/path/to/nginx.sqsh",
            }
        }

        resolved = resolve_config_with_defaults(user_config, cluster_config)

        assert resolved["frontend"]["nginx_container"] == "/path/to/nginx.sqsh"

    def test_nginx_container_no_alias_when_path(self):
        """Test that nginx_container path is kept when not an alias."""
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "/direct/container.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
            "frontend": {"nginx_container": "/direct/nginx.sqsh"},
        }

        cluster_config = {
            "containers": {
                "nginx": "/path/to/nginx.sqsh",
            }
        }

        resolved = resolve_config_with_defaults(user_config, cluster_config)

        # Should keep the original path since it's not an alias
        assert resolved["frontend"]["nginx_container"] == "/direct/nginx.sqsh"

    def test_nginx_container_no_cluster_config(self):
        """Test that nginx_container is kept when no cluster config."""
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "/container.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
            "frontend": {"nginx_container": "nginx"},
        }

        resolved = resolve_config_with_defaults(user_config, None)

        assert resolved["frontend"]["nginx_container"] == "nginx"

    def test_nginx_raise_ulimit_cluster_default(self):
        """srtslurm.yaml can set nginx_raise_ulimit when job omits frontend key."""
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "/c.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
            "frontend": {},
        }

        resolved = resolve_config_with_defaults(user_config, {"nginx_raise_ulimit": True})
        assert resolved["frontend"]["nginx_raise_ulimit"] is True

        user_explicit = {
            **user_config,
            "frontend": {"nginx_raise_ulimit": False},
        }
        resolved2 = resolve_config_with_defaults(user_explicit, {"nginx_raise_ulimit": True})
        assert resolved2["frontend"]["nginx_raise_ulimit"] is False

    def test_default_sbatch_directives_apply_as_defaults(self):
        """srtslurm.yaml can provide default sbatch directives for every job."""
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "/c.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
        }

        resolved = resolve_config_with_defaults(
            user_config,
            {"default_sbatch_directives": {"exclude": "gpu-[1,5]", "qos": "normal"}},
        )

        assert resolved["sbatch_directives"] == {
            "exclude": "gpu-[1,5]",
            "qos": "normal",
        }

    def test_default_sbatch_directives_do_not_override_job_values(self):
        """Job-level sbatch directives take precedence over srtslurm.yaml defaults."""
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "/c.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
            "sbatch_directives": {"exclude": "gpu-9"},
        }

        resolved = resolve_config_with_defaults(
            user_config,
            {"default_sbatch_directives": {"exclude": "gpu-[1,5]", "constraint": "h100"}},
        )

        assert resolved["sbatch_directives"] == {
            "exclude": "gpu-9",
            "constraint": "h100",
        }

    def test_default_health_check_applies_when_recipe_omits_it(self):
        """srtslurm.yaml can provide a default health_check block."""
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "/c.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
        }

        resolved = resolve_config_with_defaults(
            user_config,
            {"default_health_check": {"max_attempts": 540, "interval_seconds": 10}},
        )

        assert resolved["health_check"] == {"max_attempts": 540, "interval_seconds": 10}

    def test_default_health_check_does_not_override_recipe(self):
        """Recipe-level health_check wins over the cluster default."""
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "/c.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
            "health_check": {"max_attempts": 720, "interval_seconds": 10},
        }

        resolved = resolve_config_with_defaults(
            user_config,
            {"default_health_check": {"max_attempts": 540, "interval_seconds": 10}},
        )

        assert resolved["health_check"] == {"max_attempts": 720, "interval_seconds": 10}

    def test_cluster_sbatch_directives_are_not_treated_as_defaults(self):
        """srtslurm.yaml defaults must use default_sbatch_directives explicitly."""
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "/c.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
        }

        resolved = resolve_config_with_defaults(
            user_config,
            {"sbatch_directives": {"exclude": "gpu-[1,5]"}},
        )

        assert "sbatch_directives" not in resolved

    def test_power_telemetry_container_alias_resolves(self):
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "sglang", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
            "telemetry": {
                "enabled": True,
                "dcgm_exporter": {"container_image": "dcgm-exporter", "port": 9401},
            },
        }
        cluster_config = {
            "containers": {
                "sglang": "/path/to/sglang.sqsh",
                "dcgm-exporter": "/path/to/dcgm.sqsh",
            }
        }

        resolved = resolve_config_with_defaults(user_config, cluster_config)

        assert resolved["telemetry"]["dcgm_exporter"]["container_image"] == "/path/to/dcgm.sqsh"

    def test_observability_tachometer_aliases_resolve(self):
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "sglang", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
            "observability": {
                "enabled": True,
                "tachometer": {
                    "enabled": True,
                    "dcgm_exporter": {"container_image": "dcgm-exporter", "port": 9401},
                    "node_exporter": {"container_image": "node-exporter", "port": 9101},
                },
            },
        }
        cluster_config = {
            "containers": {
                "sglang": "/path/to/sglang.sqsh",
                "dcgm-exporter": "/path/to/dcgm.sqsh",
                "node-exporter": "/path/to/node.sqsh",
            }
        }

        resolved = resolve_config_with_defaults(user_config, cluster_config)

        assert resolved["observability"] == {
            "enabled": True,
            "tachometer": {
                "enabled": True,
                "dcgm_exporter": {"container_image": "/path/to/dcgm.sqsh", "port": 9401},
                "node_exporter": {"container_image": "/path/to/node.sqsh", "port": 9101},
            },
        }

    def test_tachometer_literal_paths_pass_through(self):
        from srtctl.core.config import resolve_config_with_defaults

        user_config = {
            "schema": 2,
            "name": "test",
            "model": {"path": "/model", "container": "/container.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1}},
            "observability": {
                "enabled": True,
                "tachometer": {
                    "enabled": True,
                    "dcgm_exporter": {"container_image": "/abs/dcgm.sqsh", "port": 9401},
                    "node_exporter": {"container_image": "/abs/node.sqsh", "port": 9101},
                },
            },
        }
        cluster_config = {"containers": {"dcgm-exporter": "/aliased/dcgm.sqsh"}}

        resolved = resolve_config_with_defaults(user_config, cluster_config)

        tachometer = resolved["observability"]["tachometer"]
        assert tachometer["dcgm_exporter"]["container_image"] == "/abs/dcgm.sqsh"
        assert tachometer["node_exporter"]["container_image"] == "/abs/node.sqsh"


class TestSetupScript:
    """Tests for setup_script functionality."""

    def test_setup_script_in_config(self):
        """Test setup_script can be set in config."""
        from srtctl.core.schema import (
            ModelConfig,
            ResourceConfig,
            RoleConfig,
            SrtConfig,
        )

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
            setup_script="my-setup.sh",
        )

        assert config.setup_script == "my-setup.sh"

    def test_setup_script_override_with_replace(self):
        """Test setup_script can be overridden with dataclasses.replace."""
        from dataclasses import replace

        from srtctl.core.schema import (
            ModelConfig,
            ResourceConfig,
            RoleConfig,
            SrtConfig,
        )

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
        )

        assert config.setup_script is None

        # Override with replace (simulates CLI flag behavior)
        config = replace(config, setup_script="install-sglang-main.sh")
        assert config.setup_script == "install-sglang-main.sh"

    def test_sbatch_template_includes_setup_script_env_var(self):
        """Test that sbatch template sets SRTCTL_SETUP_SCRIPT env var."""
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script
        from srtctl.core.schema import (
            ModelConfig,
            ResourceConfig,
            RoleConfig,
            SrtConfig,
        )

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
        )

        # Without setup_script
        script = generate_minimal_sbatch_script(
            config=config,
            config_path=Path("/tmp/test.yaml"),
            setup_script=None,
        )
        assert "SRTCTL_SETUP_SCRIPT" not in script

        # With setup_script
        script = generate_minimal_sbatch_script(
            config=config,
            config_path=Path("/tmp/test.yaml"),
            setup_script="install-sglang-main.sh",
        )
        assert 'export SRTCTL_SETUP_SCRIPT="install-sglang-main.sh"' in script

    def test_sbatch_template_prefetches_dynamo_wheel(self):
        """dynamo.wheel is exported and prefetched before orchestrator launch."""
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script
        from srtctl.core.schema import (
            DynamoConfig,
            DynamoSourceConfig,
            ModelConfig,
            ResourceConfig,
            RoleConfig,
            SrtConfig,
        )

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
            dynamo=DynamoConfig(
                install=True,
                source=DynamoSourceConfig(wheel="1.2.0.dev20260426"),
            ),
        )

        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))

        assert "export DYNAMO_VERSION=1.2.0.dev20260426" in script
        assert "export DYNAMO_WHEEL_NAME=ai_dynamo-1.2.0.dev20260426-py3-none-any.whl" in script
        assert 'uv run --no-project --python "${DYNAMO_PYTHON_VERSION:-3.12}" --with pip' in script
        assert "src/srtctl/runtime_scripts/dynamo_wheels.py" in script
        assert "configs/prefetch-ai-dynamo-wheel.sh" not in script

    def test_setup_script_env_var_override(self, monkeypatch):
        """Test that SRTCTL_SETUP_SCRIPT env var overrides config."""
        import os
        from dataclasses import replace

        from srtctl.core.schema import (
            ModelConfig,
            ResourceConfig,
            RoleConfig,
            SrtConfig,
        )

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
            setup_script=None,
        )

        # Simulate env var being set (like do_sweep.main does)
        monkeypatch.setenv("SRTCTL_SETUP_SCRIPT", "install-sglang-main.sh")

        setup_script_override = os.environ.get("SRTCTL_SETUP_SCRIPT")
        assert setup_script_override == "install-sglang-main.sh"

        # Apply override like do_sweep.main does
        if setup_script_override:
            config = replace(config, setup_script=setup_script_override)

        assert config.setup_script == "install-sglang-main.sh"


class TestWorkerEnvironmentTemplating:
    """Tests for per-worker environment variable templating with {node} and {node_id}."""

    def test_environment_variable_node_templating(self, monkeypatch, tmp_path):
        """Test that environment variables support {node} and {node_id} templating."""
        import os
        import subprocess
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import SGLangBackend
        from srtctl.cli.mixins.worker_stage import WorkerStageMixin
        from srtctl.core.runtime import RuntimeContext
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig
        from srtctl.core.topology import Process

        # Create temporary model and container paths
        model_path = tmp_path / "model"
        model_path.mkdir()
        container_path = tmp_path / "container.sqsh"
        container_path.touch()

        # Mock SLURM environment
        slurm_env = {
            "SLURM_JOB_ID": "12345",
            "SLURM_JOBID": "12345",
            "SLURM_NODELIST": "gpu-[01-03]",
            "SLURM_JOB_NUM_NODES": "3",
            "SRTCTL_SOURCE_DIR": str(Path(__file__).parent.parent),
        }

        def mock_scontrol(cmd, **kwargs):
            if cmd[0] == "scontrol" and "hostnames" in cmd:
                result = MagicMock()
                result.stdout = "gpu-01\ngpu-02\ngpu-03"
                result.returncode = 0
                return result
            raise subprocess.CalledProcessError(1, cmd)

        with (
            patch.dict(os.environ, slurm_env),
            patch("subprocess.run", mock_scontrol),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            # Create config with templated environment variables
            config = SrtConfig(
                name="test",
                model=ModelConfig(
                    path=str(model_path),
                    container=str(container_path),
                    precision="fp8",
                ),
                resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
                roles={
                    "prefill": RoleConfig(
                        nodes=1,
                        env={
                            "SGLANG_DG_CACHE_DIR": "/configs/dg-{node_id}",
                            "WORKER_NODE": "{node}",
                        },
                    ),
                    "decode": RoleConfig(
                        nodes=2,
                        env={
                            "SGLANG_DG_CACHE_DIR": "/configs/dg-{node_id}",
                        },
                    ),
                },
                engine=SGLangBackend(),
            )

            runtime = RuntimeContext.from_config(config, job_id="12345", log_dir_base=tmp_path)

            # Create a mock worker stage
            class MockWorkerStage(WorkerStageMixin):
                def __init__(self, config, runtime):
                    self.config = config
                    self.runtime = runtime

            worker_stage = MockWorkerStage(config, runtime)

            # Create test processes on different nodes
            processes = [
                Process(
                    node="gpu-01",
                    gpu_indices=frozenset([0, 1, 2, 3, 4, 5, 6, 7]),
                    sys_port=8081,
                    http_port=30000,
                    endpoint_mode="prefill",
                    endpoint_index=0,
                    node_rank=0,
                ),
                Process(
                    node="gpu-02",
                    gpu_indices=frozenset([0, 1, 2, 3, 4, 5, 6, 7]),
                    sys_port=8082,
                    http_port=30001,
                    endpoint_mode="decode",
                    endpoint_index=0,
                    node_rank=0,
                ),
                Process(
                    node="gpu-03",
                    gpu_indices=frozenset([0, 1, 2, 3, 4, 5, 6, 7]),
                    sys_port=8083,
                    http_port=30002,
                    endpoint_mode="decode",
                    endpoint_index=1,
                    node_rank=0,
                ),
            ]

            # Mock backend command builder and srun process to capture environment variables
            mock_backend = MagicMock()
            mock_backend.get_environment_for_mode.side_effect = config.backend.get_environment_for_mode
            mock_backend.build_worker_command.return_value = ["echo", "test"]
            mock_backend.failover = None
            mock_backend.mooncake_kv_store = None

            with patch.object(worker_stage, "config") as mock_config:
                mock_config.backend = mock_backend
                mock_config.backend_for_role.return_value = mock_backend
                mock_config.worker_container_for_role.return_value = config.model.container
                mock_config.dynamo = config.dynamo
                mock_config.frontend = config.frontend
                mock_config.profiling = config.profiling

                with patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun:
                    mock_srun.return_value = MagicMock()

                    # Test prefill worker on gpu-01 (index 0)
                    worker_stage.start_worker(processes[0], [])
                    call_kwargs = mock_srun.call_args.kwargs
                    env_vars = call_kwargs.get("env_to_set", {})

                    assert "SGLANG_DG_CACHE_DIR" in env_vars
                    assert env_vars["SGLANG_DG_CACHE_DIR"] == "/configs/dg-0"
                    assert env_vars["WORKER_NODE"] == "gpu-01"

                    # Test decode worker on gpu-02 (index 1)
                    worker_stage.start_worker(processes[1], [])
                    call_kwargs = mock_srun.call_args.kwargs
                    env_vars = call_kwargs.get("env_to_set", {})

                    assert env_vars["SGLANG_DG_CACHE_DIR"] == "/configs/dg-1"

                    # Test decode worker on gpu-03 (index 2)
                    worker_stage.start_worker(processes[2], [])
                    call_kwargs = mock_srun.call_args.kwargs
                    env_vars = call_kwargs.get("env_to_set", {})

                    assert env_vars["SGLANG_DG_CACHE_DIR"] == "/configs/dg-2"

    def test_environment_variable_unsupported_placeholder(self, monkeypatch, tmp_path):
        """Test that unsupported placeholders like {foo} remain unchanged and don't throw errors."""
        import os
        import subprocess
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import SGLangBackend
        from srtctl.cli.mixins.worker_stage import WorkerStageMixin
        from srtctl.core.runtime import RuntimeContext
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig
        from srtctl.core.topology import Process

        # Create temporary model and container paths
        model_path = tmp_path / "model"
        model_path.mkdir()
        container_path = tmp_path / "container.sqsh"
        container_path.touch()

        slurm_env = {
            "SLURM_JOB_ID": "12345",
            "SLURM_JOBID": "12345",
            "SLURM_NODELIST": "gpu-[01-02]",
            "SLURM_JOB_NUM_NODES": "2",
            "SRTCTL_SOURCE_DIR": str(Path(__file__).parent.parent),
        }

        def mock_scontrol(cmd, **kwargs):
            if cmd[0] == "scontrol" and "hostnames" in cmd:
                result = MagicMock()
                result.stdout = "gpu-01\ngpu-02"
                result.returncode = 0
                return result
            raise subprocess.CalledProcessError(1, cmd)

        with (
            patch.dict(os.environ, slurm_env),
            patch("subprocess.run", mock_scontrol),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            # Create config with unsupported template placeholders
            config = SrtConfig(
                name="test",
                model=ModelConfig(
                    path=str(model_path),
                    container=str(container_path),
                    precision="fp8",
                ),
                resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
                roles={
                    "prefill": RoleConfig(
                        nodes=1,
                        env={
                            # Mix of supported and unsupported placeholders
                            "CACHE_DIR": "/cache/{node_id}/data",
                            "UNSUPPORTED": "/path/{foo}/bar/{baz}",
                            "MIXED": "{node}-{unsupported_var}-cache",
                        },
                    ),
                    "decode": RoleConfig(nodes=1),
                },
                engine=SGLangBackend(),
            )

            runtime = RuntimeContext.from_config(config, job_id="12345", log_dir_base=tmp_path)

            class MockWorkerStage(WorkerStageMixin):
                def __init__(self, config, runtime):
                    self.config = config
                    self.runtime = runtime

            worker_stage = MockWorkerStage(config, runtime)

            process = Process(
                node="gpu-01",
                gpu_indices=frozenset([0, 1, 2, 3, 4, 5, 6, 7]),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=0,
            )

            # Mock backend command builder and srun process to capture environment variables
            mock_backend = MagicMock()
            mock_backend.get_environment_for_mode.side_effect = config.backend.get_environment_for_mode
            mock_backend.build_worker_command.return_value = ["echo", "test"]
            mock_backend.failover = None
            mock_backend.mooncake_kv_store = None

            with patch.object(worker_stage, "config") as mock_config:
                mock_config.backend = mock_backend
                mock_config.backend_for_role.return_value = mock_backend
                mock_config.worker_container_for_role.return_value = config.model.container
                mock_config.dynamo = config.dynamo
                mock_config.frontend = config.frontend
                mock_config.profiling = config.profiling

                with patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun:
                    mock_srun.return_value = MagicMock()

                    # This should NOT throw an error
                    worker_stage.start_worker(process, [])
                    call_kwargs = mock_srun.call_args.kwargs
                    env_vars = call_kwargs.get("env_to_set", {})

                    # Supported placeholder should be replaced
                    assert env_vars["CACHE_DIR"] == "/cache/0/data"

                    # Unsupported placeholders should remain unchanged
                    assert env_vars["UNSUPPORTED"] == "/path/{foo}/bar/{baz}"

                    # Mixed case: supported replaced, unsupported kept
                    assert env_vars["MIXED"] == "gpu-01-{unsupported_var}-cache"


def _infra_services(dedicated: bool) -> list[ServiceConfig]:
    """A declared etcd entry is how a recipe asks for a dedicated discovery-plane node."""
    if not dedicated:
        return []
    return [ServiceConfig(name="etcd", type="etcd", placement=ServicePlacementConfig(node="dedicated"))]


class TestInfraPlacement:
    """The discovery plane's placement and payload limit come from the declared etcd/nats services."""

    def test_no_declared_infra_services_means_shared_node_and_default_payload(self):
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
        )

        assert config.infra_dedicated_node is False
        assert config.nats_max_payload_mb is None

    def test_a_dedicated_etcd_entry_reserves_the_infra_node(self):
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
            services=_infra_services(True),
        )

        assert config.infra_dedicated_node is True


class TestNodesInfraAllocation:
    """Tests for Nodes infra node allocation."""

    def test_nodes_default_infra_equals_head(self):
        """Test that infra node equals head node by default."""
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        with patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0", "node1", "node2"]):
            nodes = Nodes.from_slurm(etcd_nats_dedicated_node=False)

        assert nodes.head == "node0"
        assert nodes.infra == "node0"  # Same as head
        assert nodes.worker == ("node0", "node1", "node2")

    def test_nodes_dedicated_infra_node(self):
        """Test that infra node is separate when dedicated node is enabled."""
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        with patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0", "node1", "node2"]):
            nodes = Nodes.from_slurm(etcd_nats_dedicated_node=True)

        assert nodes.infra == "node0"  # First node is infra-only
        assert nodes.head == "node1"  # Second node is head
        assert nodes.worker == ("node1", "node2")  # Infra node not in workers

    def test_nodes_dedicated_infra_requires_two_nodes(self):
        """Test that dedicated infra node requires at least 2 nodes."""
        from unittest.mock import patch

        import pytest

        from srtctl.core.runtime import Nodes

        with (
            patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0"]),
            pytest.raises(ValueError, match="at least 2 nodes"),
        ):
            Nodes.from_slurm(etcd_nats_dedicated_node=True)

    def test_nodes_dedicated_frontend_only(self):
        """frontend_dedicated_node alone puts head+bench on node0, client rides along."""
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        with patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0", "node1", "node2"]):
            nodes = Nodes.from_slurm(frontend_dedicated_node=True)

        assert nodes.head == "node0"
        assert nodes.bench == "node0"  # client defaults to colocating with the frontend
        assert nodes.worker == ("node1", "node2")

    def test_nodes_dedicated_client_only(self):
        """client_dedicated_node reserves the LAST node (never the first/batch node,
        since SLURM runs the do_sweep orchestrator there unsandboxed).
        """
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        with patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0", "node1", "node2"]):
            nodes = Nodes.from_slurm(client_dedicated_node=True)

        assert nodes.bench == "node2"
        assert nodes.head == "node0"  # frontend still doubles as a worker
        assert nodes.worker == ("node0", "node1")

    def test_nodes_dedicated_frontend_and_client_colocated(self):
        """Both dedicated + colocate=True (default) share the LAST node (client's
        tail reservation takes precedence over frontend's front-of-list default).
        """
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        with patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0", "node1", "node2"]):
            nodes = Nodes.from_slurm(frontend_dedicated_node=True, client_dedicated_node=True)

        assert nodes.head == "node2"
        assert nodes.bench == "node2"
        assert nodes.worker == ("node0", "node1")

    def test_nodes_dedicated_frontend_and_client_separate(self):
        """Both dedicated + colocate=False: frontend from the front, client from the tail."""
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        with patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0", "node1", "node2", "node3"]):
            nodes = Nodes.from_slurm(
                frontend_dedicated_node=True, client_dedicated_node=True, colocate_dedicated_nodes=False
            )

        assert nodes.head == "node0"
        assert nodes.bench == "node3"
        assert nodes.worker == ("node1", "node2")

    def test_nodes_dedicated_frontend_requires_two_nodes(self):
        from unittest.mock import patch

        import pytest

        from srtctl.core.runtime import Nodes

        with (
            patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0"]),
            pytest.raises(ValueError, match="at least 2 nodes"),
        ):
            Nodes.from_slurm(frontend_dedicated_node=True)

    def test_nodes_dedicated_client_requires_two_nodes(self):
        from unittest.mock import patch

        import pytest

        from srtctl.core.runtime import Nodes

        with (
            patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0"]),
            pytest.raises(ValueError, match="at least 2 nodes"),
        ):
            Nodes.from_slurm(client_dedicated_node=True)

    def test_nodes_dedicated_separate_requires_three_nodes(self):
        from unittest.mock import patch

        import pytest

        from srtctl.core.runtime import Nodes

        with (
            patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0", "node1"]),
            pytest.raises(ValueError, match="at least 3 nodes"),
        ):
            Nodes.from_slurm(frontend_dedicated_node=True, client_dedicated_node=True, colocate_dedicated_nodes=False)


class TestSbatchNodeCount:
    """Tests for sbatch node count calculation with infra config."""

    def test_sbatch_adds_node_for_dedicated_infra(self):
        """Test that sbatch script requests extra node when etcd_nats_dedicated_node is enabled."""
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        # Config with 2 worker nodes
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"prefill": RoleConfig(nodes=1, workers=1), "decode": RoleConfig(nodes=1, workers=1)},
            services=_infra_services(True),
        )

        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))

        # Should request 3 nodes: 2 workers + 1 infra
        assert "#SBATCH --nodes=3" in script

    def test_sbatch_normal_node_count_without_dedicated_infra(self):
        """Test that sbatch script uses normal node count when etcd_nats_dedicated_node is disabled."""
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        # Config with 2 worker nodes, no dedicated infra
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"prefill": RoleConfig(nodes=1, workers=1), "decode": RoleConfig(nodes=1, workers=1)},
            services=_infra_services(False),
        )

        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))

        # Should request 2 nodes: just the workers
        assert "#SBATCH --nodes=2" in script

    def _dedicated_node_config(self, **overrides):
        from srtctl.core.schema import (
            BenchmarkConfig,
            FrontendConfig,
            ModelConfig,
            ResourceConfig,
            RoleConfig,
            SrtConfig,
        )

        benchmark_kwargs = {}
        if "client_dedicated_node" in overrides:
            dedicated = overrides.pop("client_dedicated_node")
            benchmark_kwargs["placement"] = PlacementConfig(node="dedicated" if dedicated else "head")
        if "colocate_with_frontend" in overrides:
            benchmark_kwargs["colocate_with_frontend"] = overrides.pop("colocate_with_frontend")
        frontend_kwargs = {}
        if "frontend_dedicated_node" in overrides:
            dedicated = overrides.pop("frontend_dedicated_node")
            frontend_kwargs["placement"] = PlacementConfig(node="dedicated" if dedicated else "head")
        services = _infra_services(overrides.pop("etcd_nats_dedicated_node", False))

        return SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"prefill": RoleConfig(nodes=1, workers=1), "decode": RoleConfig(nodes=1, workers=1)},
            benchmark=BenchmarkConfig(**benchmark_kwargs),
            frontend=FrontendConfig(**frontend_kwargs),
            services=services,
        )

    def test_sbatch_adds_node_for_dedicated_frontend_only(self):
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script

        config = self._dedicated_node_config(frontend_dedicated_node=True)
        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))

        assert "#SBATCH --nodes=3" in script

    def test_sbatch_adds_node_for_dedicated_client_only(self):
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script

        config = self._dedicated_node_config(client_dedicated_node=True)
        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))

        assert "#SBATCH --nodes=3" in script

    def test_sbatch_adds_one_node_for_colocated_frontend_and_client(self):
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script

        config = self._dedicated_node_config(frontend_dedicated_node=True, client_dedicated_node=True)
        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))

        # 2 workers + 1 shared dedicated node
        assert "#SBATCH --nodes=3" in script

    def test_sbatch_adds_two_nodes_for_separate_frontend_and_client(self):
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script

        config = self._dedicated_node_config(
            frontend_dedicated_node=True, client_dedicated_node=True, colocate_with_frontend=False
        )
        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))

        # 2 workers + 2 separately dedicated nodes
        assert "#SBATCH --nodes=4" in script

    def test_sbatch_adds_one_node_for_all_three_colocated(self):
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script

        config = self._dedicated_node_config(
            frontend_dedicated_node=True, client_dedicated_node=True, etcd_nats_dedicated_node=True
        )
        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))

        # 2 workers + 1 shared dedicated node for infra+frontend+client
        assert "#SBATCH --nodes=3" in script

    def test_sbatch_adds_three_nodes_for_all_three_separate(self):
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script

        config = self._dedicated_node_config(
            frontend_dedicated_node=True,
            client_dedicated_node=True,
            etcd_nats_dedicated_node=True,
            colocate_with_frontend=False,
        )
        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))

        # 2 workers + 3 separately dedicated nodes
        assert "#SBATCH --nodes=5" in script

    def test_vllm_colocation_reduces_sbatch_to_one_node_when_fit(self):
        """Test vLLM P/D colocation requests one worker node when all workers fit."""
        from pathlib import Path

        from srtctl.backends import VLLMBackend
        from srtctl.cli.submit import generate_minimal_sbatch_script
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"prefill": RoleConfig(nodes=1, workers=1, gpus=4), "decode": RoleConfig(nodes=1, workers=1, gpus=4)},
            engine=VLLMBackend(allow_prefill_decode_colocation=True),
            services=_infra_services(False),
        )

        assert config.topology.total_nodes == 2
        assert config.total_nodes == 1

        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))

        assert "#SBATCH --nodes=1" in script

    def test_vllm_colocation_keeps_normal_node_count_when_not_fit(self):
        """Test vLLM P/D colocation does not reduce nodes when workers exceed one node."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"prefill": RoleConfig(nodes=1, workers=1, gpus=6), "decode": RoleConfig(nodes=1, workers=1, gpus=4)},
            engine=VLLMBackend(allow_prefill_decode_colocation=True),
        )

        assert config.total_nodes == 2

    @pytest.mark.parametrize(
        ("prefill_workers", "prefill_gpus", "decode_workers", "decode_gpus", "decode_nodes", "expected_nodes"),
        [
            (1, 4, 1, 12, 2, 3),
            (1, 4, 1, 12, "colocate", 3),
            (1, 4, 1, 4, 2, 1),
            (1, 1, 15, 1, 2, 2),
            (3, 3, 2, 3, 2, 3),
        ],
    )
    def test_vllm_colocation_requests_enough_nodes_for_actual_placement(
        self, prefill_workers, prefill_gpus, decode_workers, decode_gpus, decode_nodes, expected_nodes
    ):
        from srtctl.backends import VLLMBackend
        from srtctl.cli.submit import generate_minimal_sbatch_script
        from srtctl.core.schema import ModelConfig, ResourceConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/container.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={
                "prefill": RoleConfig(nodes=2, workers=prefill_workers, gpus=prefill_gpus),
                "decode": RoleConfig(nodes=decode_nodes, workers=decode_workers, gpus=decode_gpus),
            },
            engine=VLLMBackend(
                allow_prefill_decode_colocation=True,
                allow_prefill_decode_colocation_across_nodes=True,
            ),
            services=_infra_services(False),
        )

        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))
        assert f"#SBATCH --nodes={expected_nodes}" in script.splitlines()
        nodes = [f"node{i}" for i in range(expected_nodes)]
        endpoints = config.allocate_worker_endpoints(nodes)
        assert {node for endpoint in endpoints for node in endpoint.nodes} == set(nodes)
        gpu_slots = [
            (node, gpu)
            for endpoint in endpoints
            for rank, node in enumerate(endpoint.nodes)
            for gpu in endpoint.gpus_on_node(rank)
        ]
        assert len(gpu_slots) == len(set(gpu_slots)) == prefill_workers * prefill_gpus + decode_workers * decode_gpus

    @pytest.mark.parametrize(
        ("workers", "prefill_gpus", "across_nodes", "expected_nodes"),
        [(1, 4, False, 1), (2, 4, True, 2), (1, 6, True, 2)],
    )
    def test_vllm_spread_colocation_sizes_for_prefill_node_reuse(
        self, workers, prefill_gpus, across_nodes, expected_nodes
    ):
        from srtctl.backends import VLLMBackend
        from srtctl.cli.submit import generate_minimal_sbatch_script
        from srtctl.core.docker import DockerLauncher
        from srtctl.core.schema import ModelConfig, ResourceConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="vllm:test", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8, spread_workers=True, het_jobs=False),
            roles={
                "prefill": RoleConfig(nodes=workers, workers=workers, gpus=prefill_gpus),
                "decode": RoleConfig(nodes=workers, workers=workers, gpus=4),
            },
            engine=VLLMBackend(
                allow_prefill_decode_colocation=True,
                allow_prefill_decode_colocation_across_nodes=across_nodes,
            ),
            services=_infra_services(False),
        )

        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))
        assert f"#SBATCH --nodes={expected_nodes}" in script.splitlines()
        if expected_nodes == 1:
            assert DockerLauncher().validate(config) == []

        nodes = [f"node{i}" for i in range(expected_nodes)]
        endpoints = config.allocate_worker_endpoints(nodes)
        assert endpoints == config.allocate_worker_endpoints([*nodes, "spare"])
        if prefill_gpus == 4:
            assert [(e.nodes, e.gpu_indices) for e in endpoints if e.mode == "decode"] == [
                ((node,), frozenset(range(4, 8))) for node in nodes
            ]
        else:
            assert next(e.nodes for e in endpoints if e.mode == "decode") == ("node1",)

    @pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
    def test_vllm_spread_colocation_respects_explicit_gpu_indices(self, pinned_role):
        from srtctl.backends import VLLMBackend
        from srtctl.cli.submit import generate_minimal_sbatch_script
        from srtctl.core.schema import ModelConfig, ResourceConfig

        pinned_gpus = [0, 2, 4, 6]
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="vllm:test", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8, spread_workers=True, het_jobs=False),
            roles={
                role: RoleConfig(nodes=1, workers=1, gpus=4, gpu_indices=pinned_gpus if role == pinned_role else None)
                for role in ("prefill", "decode")
            },
            engine=VLLMBackend(allow_prefill_decode_colocation=True),
            services=_infra_services(False),
        )

        script = generate_minimal_sbatch_script(config, Path("/tmp/test.yaml"))
        assert "#SBATCH --nodes=2" in script.splitlines()
        endpoints = config.allocate_worker_endpoints(["node0", "node1"])
        assert [(ep.mode, ep.nodes, ep.gpu_indices) for ep in endpoints] == [
            (role, (f"node{i}",), frozenset(pinned_gpus if role == pinned_role else range(4)))
            for i, role in enumerate(("prefill", "decode"))
        ]


class TestVLLMPrefillDecodeColocation:
    """Tests for vLLM prefill/decode same-node packing."""

    def test_disabled_by_default_keeps_prefill_and_decode_separate(self):
        """Test vLLM preserves default P/D node separation."""
        from srtctl.backends import VLLMBackend

        endpoints = VLLMBackend().allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=4,
            gpus_per_decode=4,
            gpus_per_agg=0,
            gpus_per_node=8,
            available_nodes=("node0", "node1"),
        )

        assert endpoints[0].mode == "prefill"
        assert endpoints[0].nodes == ("node0",)
        assert endpoints[1].mode == "decode"
        assert endpoints[1].nodes == ("node1",)

    def test_colocation_requires_prefill_decode_and_valid_node_size(self):
        """Test vLLM colocation stays off for incomplete or invalid P/D topology."""
        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(allow_prefill_decode_colocation=True)

        for num_prefill, num_decode, gpus_per_node in ((0, 1, 8), (1, 0, 8), (1, 1, 0)):
            assert not backend.should_colocate_prefill_decode(
                num_prefill=num_prefill,
                num_decode=num_decode,
                num_agg=0,
                gpus_per_prefill=4,
                gpus_per_decode=4,
                gpus_per_agg=0,
                gpus_per_node=gpus_per_node,
            )

    def test_enabled_packs_prefill_and_decode_when_one_node_fits(self):
        """Test vLLM packs P/D workers together when requested and all fit."""
        from srtctl.backends import VLLMBackend

        endpoints = VLLMBackend(allow_prefill_decode_colocation=True).allocate_endpoints(
            num_prefill=2,
            num_decode=2,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=2,
            gpus_per_agg=0,
            gpus_per_node=8,
            available_nodes=("node0", "node1"),
        )

        prefill_eps = [ep for ep in endpoints if ep.mode == "prefill"]
        decode_eps = [ep for ep in endpoints if ep.mode == "decode"]

        assert [ep.nodes for ep in prefill_eps] == [("node0",), ("node0",)]
        assert [ep.gpu_indices for ep in prefill_eps] == [frozenset({0, 1}), frozenset({2, 3})]
        assert [ep.nodes for ep in decode_eps] == [("node0",), ("node0",)]
        assert [ep.gpu_indices for ep in decode_eps] == [frozenset({4, 5}), frozenset({6, 7})]

    def test_same_node_prefill_decode_ports_do_not_collide(self):
        """Test same-node vLLM P/D workers get distinct listener ports."""
        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(allow_prefill_decode_colocation=True)
        endpoints = backend.allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=4,
            gpus_per_decode=4,
            gpus_per_agg=0,
            gpus_per_node=8,
            available_nodes=("node0", "node1"),
        )

        processes = backend.endpoints_to_processes(endpoints)
        prefill = next(p for p in processes if p.endpoint_mode == "prefill")
        decode = next(p for p in processes if p.endpoint_mode == "decode")

        assert prefill.node == decode.node == "node0"
        assert prefill.http_port == SGLANG_HTTP_PORT_BASE
        assert decode.http_port == SGLANG_HTTP_PORT_BASE + SGLANG_HTTP_PORT_STRIDE
        # vLLM hands KV over its NIXL side channel; it has no bootstrap rendezvous.
        assert prefill.bootstrap_port is None

        bound_ports = [
            port
            for process in processes
            for port in (process.http_port, process.bootstrap_port, process.kv_events_port, process.nixl_port)
            if port
        ]
        assert len(bound_ports) == len(set(bound_ports))

    def test_same_node_dp_prefill_decode_ports_do_not_collide(self):
        """Test same-node DP P/D endpoints get distinct per-endpoint port ranges."""
        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(
            allow_prefill_decode_colocation=True,
            dp_launch_mode="per_gpu",
            roles={
                "prefill": RoleConfig(args={"data-parallel-size": 4, "enable-expert-parallel": True}),
                "decode": RoleConfig(args={"data-parallel-size": 4, "enable-expert-parallel": True}),
            },
        )
        endpoints = backend.allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=4,
            gpus_per_decode=4,
            gpus_per_agg=0,
            gpus_per_node=8,
            available_nodes=("node0", "node1"),
        )

        processes = backend.endpoints_to_processes(endpoints)
        prefill = [p for p in processes if p.endpoint_mode == "prefill"]
        decode = [p for p in processes if p.endpoint_mode == "decode"]

        assert len(prefill) == 4
        assert len(decode) == 4
        assert {p.node for p in prefill + decode} == {"node0"}
        assert {p.dp_rpc_port for p in prefill} == {VLLM_DATA_PARALLEL_RPC_PORT}
        assert {p.dp_rpc_port for p in decode} == {VLLM_DATA_PARALLEL_RPC_PORT + 1}
        assert {p.nixl_port for p in prefill} == {VLLM_NIXL_PORT_BASE}
        assert {p.nixl_port for p in decode} == {VLLM_NIXL_PORT_BASE + 4}

        leader_ports = [
            port for process in prefill + decode for port in (process.http_port, process.bootstrap_port) if port
        ]
        assert sorted(leader_ports) == [SGLANG_HTTP_PORT_BASE, SGLANG_HTTP_PORT_BASE + SGLANG_HTTP_PORT_STRIDE]

        prefill_actual_nixl_ports = {next(iter(p.nixl_port for p in prefill)) + p.node_rank for p in prefill}
        decode_actual_nixl_ports = {next(iter(p.nixl_port for p in decode)) + p.node_rank for p in decode}
        assert prefill_actual_nixl_ports == {VLLM_NIXL_PORT_BASE + i for i in range(4)}
        assert decode_actual_nixl_ports == {VLLM_NIXL_PORT_BASE + 4 + i for i in range(4)}
        assert prefill_actual_nixl_ports.isdisjoint(decode_actual_nixl_ports)

    def test_enabled_does_not_pack_when_one_node_does_not_fit(self):
        """Test vLLM falls back to separated P/D nodes when total GPUs do not fit."""
        from srtctl.backends import VLLMBackend

        endpoints = VLLMBackend(allow_prefill_decode_colocation=True).allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=6,
            gpus_per_decode=4,
            gpus_per_agg=0,
            gpus_per_node=8,
            available_nodes=("node0", "node1"),
        )

        assert endpoints[0].mode == "prefill"
        assert endpoints[0].nodes == ("node0",)
        assert endpoints[1].mode == "decode"
        assert endpoints[1].nodes == ("node1",)


class TestHetJobsValidation:
    """SrtConfig.__post_init__ validation for `resources.het_jobs: true`."""

    def _make(self, **overrides):
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        layout = dict(prefill_nodes=12, decode_nodes=10, prefill_workers=12, decode_workers=10)
        facts = dict(gpu_type="gb200", gpus_per_node=4, het_jobs=True)
        backend = overrides.pop("backend", None)
        for key, value in overrides.items():
            (layout if key.startswith(("prefill_", "decode_", "agg_")) else facts)[key] = value
        roles = {}
        for role in ("prefill", "decode", "agg"):
            spec = {k: layout[f"{role}_{k}"] for k in ("nodes", "workers") if layout.get(f"{role}_{k}") is not None}
            if spec:
                roles[role] = RoleConfig(**spec)
        kwargs = dict(
            name="t",
            model=ModelConfig(path="/m", container="/c.sqsh", precision="fp8"),
            resources=ResourceConfig(**facts),
            roles=roles,
        )
        if backend is not None:
            kwargs["engine"] = backend
        return SrtConfig, kwargs

    def test_het_jobs_passes_with_disagg_sglang(self):
        SrtConfig, kwargs = self._make()
        cfg = SrtConfig(**kwargs)
        assert cfg.resources.het_jobs is True

    def test_het_jobs_rejected_in_agg_mode(self):
        import pytest
        from marshmallow import ValidationError

        SrtConfig, kwargs = self._make(
            prefill_nodes=None,
            decode_nodes=None,
            prefill_workers=None,
            decode_workers=None,
            agg_nodes=2,
            agg_workers=2,
        )
        with pytest.raises(ValidationError, match="disaggregated layout"):
            SrtConfig(**kwargs)

    def test_het_jobs_rejected_on_trtllm(self):
        import pytest
        from marshmallow import ValidationError

        from srtctl.backends import TRTLLMBackend

        SrtConfig, kwargs = self._make(backend=TRTLLMBackend())
        with pytest.raises(ValidationError, match="only supported on the sglang backend"):
            SrtConfig(**kwargs)

    def test_het_jobs_rejected_with_zero_nodes(self):
        import pytest
        from marshmallow import ValidationError

        SrtConfig, kwargs = self._make(prefill_nodes=None)
        with pytest.raises(ValidationError, match="prefill.nodes >= 1"):
            SrtConfig(**kwargs)

    def test_het_jobs_off_is_unrestricted(self):
        """Recipe with het_jobs=None or False should not trigger het validation."""
        from srtctl.backends import TRTLLMBackend
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        # trtllm + agg is fine when het is off — would only fail if het_jobs were True.
        cfg = SrtConfig(
            name="t",
            model=ModelConfig(path="/m", container="/c.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="gb200", gpus_per_node=4, het_jobs=False),
            roles={"agg": RoleConfig(nodes=2, workers=2)},
            engine=TRTLLMBackend(),
        )
        assert cfg.resources.het_jobs is False

    def test_het_jobs_rejected_with_frontend_dedicated_node(self):
        import pytest
        from marshmallow import ValidationError

        from srtctl.core.schema import FrontendConfig

        SrtConfig, kwargs = self._make()
        kwargs["frontend"] = FrontendConfig(placement=PlacementConfig(node="dedicated"))
        with pytest.raises(ValidationError, match="not supported together with het_jobs"):
            SrtConfig(**kwargs)

    def test_het_jobs_rejected_with_client_dedicated_node(self):
        import pytest
        from marshmallow import ValidationError

        from srtctl.core.schema import BenchmarkConfig

        SrtConfig, kwargs = self._make()
        kwargs["benchmark"] = BenchmarkConfig(placement=PlacementConfig(node="dedicated"))
        with pytest.raises(ValidationError, match="not supported together with het_jobs"):
            SrtConfig(**kwargs)


class TestDedicatedNodeValidation:
    """SrtConfig.__post_init__ allows combining all dedicated-node flags."""

    def test_allows_infra_and_frontend_dedicated_node_together(self):
        from srtctl.core.schema import FrontendConfig, ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        cfg = SrtConfig(
            name="t",
            model=ModelConfig(path="/m", container="/c.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
            services=_infra_services(True),
            frontend=FrontendConfig(placement=PlacementConfig(node="dedicated")),
        )
        assert cfg.infra_dedicated_node is True
        assert cfg.frontend.placement.dedicated is True

    def test_allows_infra_and_client_dedicated_node_together(self):
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        cfg = SrtConfig(
            name="t",
            model=ModelConfig(path="/m", container="/c.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
            services=_infra_services(True),
            benchmark=BenchmarkConfig(placement=PlacementConfig(node="dedicated")),
        )
        assert cfg.infra_dedicated_node is True
        assert cfg.benchmark.placement.dedicated is True

    def test_allows_frontend_and_client_dedicated_node_together(self):
        from srtctl.core.schema import (
            BenchmarkConfig,
            FrontendConfig,
            ModelConfig,
            ResourceConfig,
            RoleConfig,
            SrtConfig,
        )

        cfg = SrtConfig(
            name="t",
            model=ModelConfig(path="/m", container="/c.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
            frontend=FrontendConfig(placement=PlacementConfig(node="dedicated")),
            benchmark=BenchmarkConfig(placement=PlacementConfig(node="dedicated"), colocate_with_frontend=False),
        )
        assert cfg.frontend.placement.dedicated is True
        assert cfg.benchmark.placement.dedicated is True
        assert cfg.benchmark.colocate_with_frontend is False


class TestDedicatedPlacementIsTheHeadLocation:
    """`placement.node: dedicated` reserves a node and resolves to the head location, so a
    dedicated node can never be routed elsewhere and left idle."""

    def test_dedicated_resolves_to_head_for_frontend_and_client(self):
        from srtctl.core.schema import (
            BenchmarkConfig,
            FrontendConfig,
            ModelConfig,
            ResourceConfig,
            RoleConfig,
            SrtConfig,
        )

        cfg = SrtConfig(
            name="t",
            model=ModelConfig(path="/m", container="/c.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"agg": RoleConfig(nodes=1)},
            frontend=FrontendConfig(placement=PlacementConfig(node="dedicated")),
            benchmark=BenchmarkConfig(placement=PlacementConfig(node="dedicated")),
        )
        assert cfg.frontend.placement.dedicated and cfg.frontend.placement.location == "head"
        assert cfg.benchmark.placement.dedicated and cfg.benchmark.placement.location == "head"
        assert PlacementConfig(node="first_decode").location == "first_decode"


class TestNodesAllThreeDedicated:
    """Tests for combining etcd/nats + frontend + client dedicated-node flags."""

    def test_all_three_colocate_on_one_node(self):
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        with patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0", "node1", "node2"]):
            nodes = Nodes.from_slurm(
                frontend_dedicated_node=True,
                client_dedicated_node=True,
                etcd_nats_dedicated_node=True,
                colocate_dedicated_nodes=True,
            )

        # All three share the LAST node — the client's tail reservation takes
        # precedence, keeping the shared node off the SLURM batch/orchestrator node.
        assert nodes.head == "node2"
        assert nodes.bench == "node2"
        assert nodes.infra == "node2"
        assert nodes.worker == ("node0", "node1")

    def test_all_three_get_separate_nodes_when_not_colocated(self):
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        with patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0", "node1", "node2", "node3"]):
            nodes = Nodes.from_slurm(
                frontend_dedicated_node=True,
                client_dedicated_node=True,
                etcd_nats_dedicated_node=True,
                colocate_dedicated_nodes=False,
            )

        # infra/frontend reserved from the front, client from the tail.
        assert nodes.infra == "node0"
        assert nodes.head == "node1"
        assert nodes.bench == "node3"
        assert nodes.worker == ("node2",)

    def test_infra_and_frontend_colocate_client_not_requested(self):
        """etcd/nats + frontend dedicated (colocated); client not dedicated still rides along."""
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        with patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["node0", "node1", "node2"]):
            nodes = Nodes.from_slurm(
                frontend_dedicated_node=True,
                etcd_nats_dedicated_node=True,
                colocate_dedicated_nodes=True,
            )

        assert nodes.head == "node0"
        assert nodes.infra == "node0"
        assert nodes.bench == "node0"  # not requested, falls back to head
        assert nodes.worker == ("node1", "node2")


class TestHetComponents:
    """Topology.het_components() shape."""

    def _resources(self, *, het_jobs=True, prefill_nodes=12, decode_nodes=10, prefill_workers=12, decode_workers=10):
        from srtctl.core.schema import RoleConfig, Topology

        return Topology(
            roles={
                "prefill": RoleConfig(nodes=prefill_nodes, workers=prefill_workers),
                "decode": RoleConfig(nodes=decode_nodes, workers=decode_workers),
            },
            gpus_per_node=4,
            het_jobs=het_jobs,
        )

    def test_het_components_returns_two_components(self):
        r = self._resources()
        components = r.het_components(infra_dedicated=False)
        assert components is not None
        prefill, decode = components
        assert prefill.name == "prefill"
        assert prefill.group == 0
        assert prefill.nodes == 12
        assert prefill.segment == 12
        assert decode.name == "decode"
        assert decode.group == 1
        assert decode.nodes == 10
        assert decode.segment == 10

    def test_het_components_folds_infra_into_prefill(self):
        r = self._resources()
        components = r.het_components(infra_dedicated=True)
        assert components is not None
        prefill, decode = components
        # prefill_nodes (12) + 1 dedicated infra
        assert prefill.nodes == 13
        assert prefill.segment == 13
        # decode unchanged
        assert decode.nodes == 10
        assert decode.segment == 10

    def test_het_components_none_when_off(self):
        r = self._resources(het_jobs=False)
        assert r.het_components(infra_dedicated=False) is None

    def test_het_components_cluster_default_applies_when_recipe_none(self):
        r = self._resources(het_jobs=None)
        # cluster_default=False -> off
        assert r.het_components(infra_dedicated=False) is None
        # cluster_default=True -> on
        assert r.het_components(infra_dedicated=False, cluster_default=True) is not None


class TestHetJobsSbatchScript:
    """generate_minimal_sbatch_script() emits het structure when het_jobs is True."""

    def _config(self, *, het_jobs, infra_dedicated):
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        return SrtConfig(
            name="t",
            model=ModelConfig(path="/m", container="/c.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="gb200", gpus_per_node=4, het_jobs=het_jobs),
            roles={"prefill": RoleConfig(nodes=12, workers=12), "decode": RoleConfig(nodes=10, workers=10)},
            services=_infra_services(infra_dedicated),
        )

    def test_emits_hetjob_separator_and_two_segments(self):
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script

        cfg = self._config(het_jobs=True, infra_dedicated=False)
        script = generate_minimal_sbatch_script(cfg, Path("/tmp/test.yaml"))

        assert script.count("#SBATCH hetjob") == 1
        assert "#SBATCH --segment=12" in script
        assert "#SBATCH --segment=10" in script
        # SLURM het-jobs need --account/--time/--partition repeated per component
        # (each #SBATCH directive applies to the component it follows, not the job).
        assert script.count("#SBATCH --account=") == 2
        assert script.count("#SBATCH --partition=") == 2
        # --output is job-wide (only one log file), so it appears once at the top.
        assert script.count("#SBATCH --output=") == 1
        # Per-component --nodes lines
        assert "#SBATCH --nodes=12" in script
        assert "#SBATCH --nodes=10" in script

    def test_infra_folds_into_prefill_component(self):
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script

        cfg = self._config(het_jobs=True, infra_dedicated=True)
        script = generate_minimal_sbatch_script(cfg, Path("/tmp/test.yaml"))

        # prefill component grows by 1 for the dedicated infra node
        assert "#SBATCH --nodes=13" in script
        assert "#SBATCH --segment=13" in script
        assert "#SBATCH --nodes=10" in script
        assert "#SBATCH --segment=10" in script

    def test_no_hetjob_block_when_off(self):
        from pathlib import Path

        from srtctl.cli.submit import generate_minimal_sbatch_script

        cfg = self._config(het_jobs=False, infra_dedicated=False)
        script = generate_minimal_sbatch_script(cfg, Path("/tmp/test.yaml"))
        assert "#SBATCH hetjob" not in script
        # Single --nodes line (12 prefill + 10 decode = 22)
        assert "#SBATCH --nodes=22" in script


class TestDedicatedNodeRejectedForClusterDefaultHet:
    """A recipe with resources.het_jobs unset (None) passes SrtConfig validation

    (which only checks the explicit `true` case), but should still be rejected
    before submission if the cluster's use_het_jobs default resolves the job
    to heterogeneous — otherwise it fails only after SLURM already granted a
    heterogeneous allocation.
    """

    def _config(self, *, dedicated_frontend=False, dedicated_client=False):
        from srtctl.core.schema import (
            BenchmarkConfig,
            FrontendConfig,
            ModelConfig,
            ResourceConfig,
            RoleConfig,
            SrtConfig,
        )

        return SrtConfig(
            name="t",
            model=ModelConfig(path="/m", container="/c.sqsh", precision="fp8"),
            resources=ResourceConfig(gpu_type="gb200", gpus_per_node=4, het_jobs=None),
            roles={"prefill": RoleConfig(nodes=12, workers=12), "decode": RoleConfig(nodes=10, workers=10)},
            frontend=FrontendConfig(placement=PlacementConfig(node="dedicated" if dedicated_frontend else "head")),
            benchmark=BenchmarkConfig(placement=PlacementConfig(node="dedicated" if dedicated_client else "head")),
        )

    def test_rejects_frontend_dedicated_node_when_cluster_default_is_het(self):
        from pathlib import Path
        from unittest.mock import patch

        import pytest

        from srtctl.cli.submit import generate_minimal_sbatch_script

        cfg = self._config(dedicated_frontend=True)
        with (
            patch(
                "srtctl.cli.submit.get_srtslurm_setting",
                side_effect=lambda key, default=None: True if key == "use_het_jobs" else default,
            ),
            pytest.raises(ValueError, match="not supported with heterogeneous"),
        ):
            generate_minimal_sbatch_script(cfg, Path("/tmp/test.yaml"))

    def test_rejects_client_dedicated_node_when_cluster_default_is_het(self):
        from pathlib import Path
        from unittest.mock import patch

        import pytest

        from srtctl.cli.submit import generate_minimal_sbatch_script

        cfg = self._config(dedicated_client=True)
        with (
            patch(
                "srtctl.cli.submit.get_srtslurm_setting",
                side_effect=lambda key, default=None: True if key == "use_het_jobs" else default,
            ),
            pytest.raises(ValueError, match="not supported with heterogeneous"),
        ):
            generate_minimal_sbatch_script(cfg, Path("/tmp/test.yaml"))

    def test_allows_dedicated_node_when_cluster_default_is_not_het(self):
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.cli.submit import generate_minimal_sbatch_script

        cfg = self._config(dedicated_frontend=True)
        with patch(
            "srtctl.cli.submit.get_srtslurm_setting",
            side_effect=lambda key, default=None: False if key == "use_het_jobs" else default,
        ):
            script = generate_minimal_sbatch_script(cfg, Path("/tmp/test.yaml"))
        assert "#SBATCH hetjob" not in script


class TestNodesHetGroupParsing:
    """Nodes.from_slurm reads SLURM_HET_SIZE/SLURM_JOB_NODELIST_HET_GROUP_*."""

    def test_from_slurm_returns_het_layout(self):
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        het_lists = [
            ["gb200-01", "gb200-02", "gb200-03"],  # group 0: prefill (+ infra)
            ["gb200-04", "gb200-05"],  # group 1: decode
        ]
        with patch("srtctl.core.runtime.get_slurm_het_nodelists", return_value=het_lists):
            nodes = Nodes.from_slurm(etcd_nats_dedicated_node=False)

        assert nodes.het is True
        assert nodes.prefill_group == ("gb200-01", "gb200-02", "gb200-03")
        assert nodes.decode_group == ("gb200-04", "gb200-05")
        assert nodes.worker == ("gb200-01", "gb200-02", "gb200-03", "gb200-04", "gb200-05")

    def test_from_slurm_het_with_dedicated_infra(self):
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        het_lists = [
            ["gb200-00", "gb200-01", "gb200-02"],  # group 0: [infra, prefill...]
            ["gb200-03", "gb200-04"],  # group 1: decode
        ]
        with patch("srtctl.core.runtime.get_slurm_het_nodelists", return_value=het_lists):
            nodes = Nodes.from_slurm(etcd_nats_dedicated_node=True)

        assert nodes.infra == "gb200-00"
        assert nodes.head == "gb200-01"
        assert nodes.prefill_group == ("gb200-01", "gb200-02")
        assert nodes.decode_group == ("gb200-03", "gb200-04")
        # Infra node carved out of worker pool
        assert "gb200-00" not in nodes.worker

    def test_het_group_for_returns_correct_group(self):
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        het_lists = [["p0", "p1"], ["d0", "d1"]]
        with patch("srtctl.core.runtime.get_slurm_het_nodelists", return_value=het_lists):
            nodes = Nodes.from_slurm(etcd_nats_dedicated_node=False)

        assert nodes.het_group_for("p0") == 0
        assert nodes.het_group_for("d0") == 1
        assert nodes.het_group_for("unknown") is None

    def test_het_group_for_returns_none_on_non_het(self):
        from unittest.mock import patch

        from srtctl.core.runtime import Nodes

        with (
            patch("srtctl.core.runtime.get_slurm_het_nodelists", return_value=None),
            patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["n0", "n1"]),
        ):
            nodes = Nodes.from_slurm(etcd_nats_dedicated_node=False)

        assert nodes.het is False
        assert nodes.het_group_for("n0") is None


class TestVLLMDataParallelMode:
    """Tests for vLLM DP+EP (Data Parallel + Expert Parallel) mode."""

    def test_dp_mode_detection(self):
        """Test that DP mode is correctly detected from config."""
        from srtctl.backends import VLLMBackend

        # No DP mode when data-parallel-size is not set
        backend = VLLMBackend(
            roles={
                "prefill": RoleConfig(args={"tensor-parallel-size": 8}),
                "decode": RoleConfig(args={"tensor-parallel-size": 4}),
            }
        )
        assert backend.is_dp_mode("prefill") is False
        assert backend.is_dp_mode("decode") is False

        # DP mode detected when data-parallel-size is set
        backend_dp = VLLMBackend(
            roles={
                "prefill": RoleConfig(args={"data-parallel-size": 16, "enable-expert-parallel": True}),
                "decode": RoleConfig(args={"data-parallel-size": 16, "enable-expert-parallel": True}),
            }
        )
        assert backend_dp.is_dp_mode("prefill") is True
        assert backend_dp.is_dp_mode("decode") is True
        assert backend_dp._get_dp_size("prefill") == 16

        backend_dp1 = VLLMBackend(
            roles={"prefill": RoleConfig(args={"data-parallel-size": 1, "pipeline-parallel-size": 6})}
        )
        assert backend_dp1._get_dp_size("prefill") == 1
        assert backend_dp1.is_dp_mode("prefill") is False

    def test_dp_per_gpu_mode_creates_per_gpu_processes(self):
        """The deprecated compatibility mode still creates one process per GPU."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_gpu",
            roles={"prefill": RoleConfig(args={"data-parallel-size": 16, "enable-expert-parallel": True})},
        )

        # Create an endpoint spanning 2 nodes with 8 GPUs each = 16 GPUs total
        endpoint = Endpoint(
            mode="prefill",
            index=0,
            nodes=("node0", "node1"),
            gpu_indices=frozenset(range(8)),
            gpus_per_node=8,
        )

        processes = backend.endpoints_to_processes([endpoint])

        # Should create 16 processes (1 per GPU), not 2 (1 per node)
        assert len(processes) == 16

        # Each process should have exactly 1 GPU
        for proc in processes:
            assert len(proc.gpu_indices) == 1

        # First 8 processes on node0, next 8 on node1
        node0_processes = [p for p in processes if p.node == "node0"]
        node1_processes = [p for p in processes if p.node == "node1"]
        assert len(node0_processes) == 8
        assert len(node1_processes) == 8

        # GPU indices should be 0-7 on each node
        node0_gpus = {list(p.gpu_indices)[0] for p in node0_processes}
        node1_gpus = {list(p.gpu_indices)[0] for p in node1_processes}
        assert node0_gpus == {0, 1, 2, 3, 4, 5, 6, 7}
        assert node1_gpus == {0, 1, 2, 3, 4, 5, 6, 7}

        # dp_rank (stored in node_rank) should go from 0 to 15
        dp_ranks = [p.node_rank for p in processes]
        assert dp_ranks == list(range(16))

    def test_dp_size_one_pp_across_nodes_uses_nnodes_not_dp_ranks(self):
        """PP6 on 2×3 GPUs is TP/PP launch, not one DP rank owning 6 GPUs."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import allocate_endpoints

        backend = VLLMBackend(
            roles={
                "prefill": RoleConfig(
                    args={
                        "tensor-parallel-size": 1,
                        "pipeline-parallel-size": 6,
                        "data-parallel-size": 1,
                    }
                )
            }
        )
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=0,
            num_agg=0,
            gpus_per_prefill=6,
            gpus_per_decode=1,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
        )
        assert endpoints[0].total_gpus == 6
        assert endpoints[0].gpu_indices == frozenset({0, 1, 2})

        processes = backend.endpoints_to_processes(endpoints)
        assert len(processes) == 2
        assert [p.node for p in processes] == ["node0", "node1"]
        assert all(p.gpu_indices == frozenset({0, 1, 2}) for p in processes)
        assert [p.node_rank for p in processes] == [0, 1]

        mock_runtime = MagicMock()
        mock_runtime.model_path = Path("/model")
        mock_runtime.is_hf_model = False
        mock_runtime.request_plane = "tcp"

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            follower = backend.build_worker_command(
                process=processes[1],
                endpoint_processes=processes,
                runtime=mock_runtime,
            )

        assert follower[follower.index("--nnodes") + 1] == "2"
        assert follower[follower.index("--node-rank") + 1] == "1"
        assert "--headless" in follower
        assert "--data-parallel-rank" not in follower
        assert follower[follower.index("--pipeline-parallel-size") + 1] == "6"
        assert follower[follower.index("--data-parallel-size") + 1] == "1"
        assert follower[follower.index("--device-ids") + 1] == "0,1,2"

    def test_dp_mode_defaults_to_per_node_processes(self):
        """DP defaults to one process per node with rank-sized port blocks."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            roles={"prefill": RoleConfig(args={"data-parallel-size": 8, "enable-expert-parallel": True})}
        )
        endpoint = Endpoint(
            mode="prefill",
            index=0,
            nodes=("node0", "node1"),
            gpu_indices=frozenset(range(4)),
            gpus_per_node=4,
            het_group=1,
        )

        processes = backend.endpoints_to_processes([endpoint])

        assert len(processes) == 2
        assert [p.node for p in processes] == ["node0", "node1"]
        assert all(p.gpu_indices == frozenset(range(4)) for p in processes)
        assert [p.node_rank for p in processes] == [0, 4]
        assert [p.kv_events_port for p in processes] == [KV_EVENTS_PORT_BASE, KV_EVENTS_PORT_BASE + 4]
        assert {p.nixl_port for p in processes} == {VLLM_NIXL_PORT_BASE}
        assert {p.dp_rpc_port for p in processes} == {VLLM_DATA_PARALLEL_RPC_PORT}
        assert {p.het_group for p in processes} == {1}
        assert all(p.http_port > 0 for p in processes)
        assert all(p.bootstrap_port is None for p in processes)

    def test_dp_per_node_mode_allocates_non_overlapping_endpoint_ports(self):
        """Co-located per-node DP endpoints get disjoint coordination ranges."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={"decode": RoleConfig(args={"data-parallel-size": 4, "enable-expert-parallel": True})},
        )
        endpoints = [
            Endpoint(
                mode="decode",
                index=0,
                nodes=("node0",),
                gpu_indices=frozenset(range(4)),
                gpus_per_node=8,
            ),
            Endpoint(
                mode="decode",
                index=1,
                nodes=("node0",),
                gpu_indices=frozenset(range(4, 8)),
                gpus_per_node=8,
            ),
        ]

        processes = backend.endpoints_to_processes(endpoints)

        assert [p.kv_events_port for p in processes] == [KV_EVENTS_PORT_BASE, KV_EVENTS_PORT_BASE + 4]
        assert [p.nixl_port for p in processes] == [VLLM_NIXL_PORT_BASE, VLLM_NIXL_PORT_BASE + 4]
        assert [p.dp_rpc_port for p in processes] == [
            VLLM_DATA_PARALLEL_RPC_PORT,
            VLLM_DATA_PARALLEL_RPC_PORT + 1,
        ]

    def test_dp_per_node_mode_rejects_dp_size_mismatch(self):
        """The configured global DP size must match the allocated GPUs."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(dp_launch_mode="per_node", roles={"prefill": RoleConfig(args={"data-parallel-size": 7})})
        endpoint = Endpoint(
            mode="prefill",
            index=0,
            nodes=("node0", "node1"),
            gpu_indices=frozenset(range(4)),
            gpus_per_node=4,
        )

        with pytest.raises(ValueError, match="data-parallel-size=7"):
            backend.endpoints_to_processes([endpoint])

    def test_dp_per_node_mode_allows_tensor_parallel_ranks(self):
        """A DP rank may span several GPUs; size ranks by tensor-parallel-size."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={"prefill": RoleConfig(args={"data-parallel-size": 2, "tensor-parallel-size": 8})},
        )
        endpoint = Endpoint(
            mode="prefill",
            index=0,
            nodes=("node0", "node1"),
            gpu_indices=frozenset(range(8)),
            gpus_per_node=8,
        )

        processes = backend.endpoints_to_processes([endpoint])

        # One process per node, each owning a single TP8 data-parallel rank.
        assert len(processes) == 2
        assert [p.node_rank for p in processes] == [0, 1]

    def test_dp_per_node_tp_times_dp_matches_gpus(self):
        """TP×DP (not DP alone) must equal the endpoint GPU count."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={
                "decode": RoleConfig(
                    args={
                        "data-parallel-size": 4,
                        "tensor-parallel-size": 4,
                        "enable-expert-parallel": True,
                    }
                )
            },
        )
        endpoint = Endpoint(
            mode="decode",
            index=0,
            nodes=("node0", "node1", "node2", "node3"),
            gpu_indices=frozenset(range(4)),
            gpus_per_node=4,
        )

        processes = backend.endpoints_to_processes([endpoint])

        assert len(processes) == 4
        assert [p.node for p in processes] == ["node0", "node1", "node2", "node3"]
        assert all(p.gpu_indices == frozenset(range(4)) for p in processes)
        assert [p.node_rank for p in processes] == [0, 1, 2, 3]

    def test_dp_per_node_tp2_keeps_multiple_local_ranks(self):
        """Two DP ranks per node when TP=2 on a 4-GPU node."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={
                "decode": RoleConfig(
                    args={
                        "data-parallel-size": 8,
                        "tensor-parallel-size": 2,
                        "enable-expert-parallel": True,
                    }
                )
            },
        )
        endpoint = Endpoint(
            mode="decode",
            index=0,
            nodes=("node0", "node1", "node2", "node3"),
            gpu_indices=frozenset(range(4)),
            gpus_per_node=4,
        )

        processes = backend.endpoints_to_processes([endpoint])

        assert len(processes) == 4
        assert [p.node_rank for p in processes] == [0, 2, 4, 6]

    def test_dp_per_node_rejects_tp_that_does_not_fit_node(self):
        """TP×DP world size must match GPUs allocated to the endpoint."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={
                "decode": RoleConfig(
                    args={
                        "data-parallel-size": 2,
                        "tensor-parallel-size": 8,
                        "enable-expert-parallel": True,
                    }
                )
            },
        )
        endpoint = Endpoint(
            mode="decode",
            index=0,
            nodes=("node0",),
            gpu_indices=frozenset(range(4)),
            gpus_per_node=4,
        )

        with pytest.raises(ValueError, match="require 16 GPUs"):
            backend.endpoints_to_processes([endpoint])

    def test_dp_per_gpu_groups_gpus_by_tp(self):
        """per_gpu launches one process per DP rank, owning TP GPUs."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_gpu",
            roles={
                "decode": RoleConfig(
                    args={
                        "data-parallel-size": 4,
                        "tensor-parallel-size": 4,
                        "enable-expert-parallel": True,
                    }
                )
            },
        )
        endpoint = Endpoint(
            mode="decode",
            index=0,
            nodes=("node0", "node1", "node2", "node3"),
            gpu_indices=frozenset(range(4)),
            gpus_per_node=4,
        )

        processes = backend.endpoints_to_processes([endpoint])

        assert len(processes) == 4
        assert [p.node for p in processes] == ["node0", "node1", "node2", "node3"]
        assert all(p.gpu_indices == frozenset(range(4)) for p in processes)
        assert [p.node_rank for p in processes] == [0, 1, 2, 3]

    def test_dp_per_node_mode_rejects_tensor_parallel_mismatch(self):
        """dp_size x tp_size must still account for every allocated GPU."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={"prefill": RoleConfig(args={"data-parallel-size": 3, "tensor-parallel-size": 8})},
        )
        endpoint = Endpoint(
            mode="prefill",
            index=0,
            nodes=("node0", "node1"),
            gpu_indices=frozenset(range(8)),
            gpus_per_node=8,
        )

        with pytest.raises(ValueError, match="tensor-parallel-size=8"):
            backend.endpoints_to_processes([endpoint])

    def test_dp_per_node_mode_rejects_headless(self):
        """Headless node processes cannot satisfy per-node Dynamo health expectations."""
        from marshmallow import ValidationError

        from srtctl.backends import VLLMBackend

        with pytest.raises(ValidationError, match="remove headless"):
            VLLMBackend(
                dp_launch_mode="per_node",
                roles={"decode": RoleConfig(args={"data-parallel-size": 8, "headless": True})},
            )

    def test_direct_vllm_dp_mode_keeps_single_process(self):
        """Direct vllm serve supervises local DP ranks from one process."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(roles={"agg": RoleConfig(args={"data-parallel-size": 8, "enable-expert-parallel": True})})

        endpoint = Endpoint(
            mode="agg",
            index=0,
            nodes=("node0",),
            gpu_indices=frozenset(range(8)),
            gpus_per_node=8,
        )

        processes = backend.endpoints_to_processes([endpoint], frontend_type="vllm")

        assert len(processes) == 1
        assert processes[0].node == "node0"
        assert processes[0].gpu_indices == frozenset(range(8))

    @pytest.mark.parametrize("frontend_type", ["vllm", "smg"])
    def test_direct_multi_node_dp_serves_one_api_on_the_leader(self, frontend_type):
        """A direct worker that no router expands owns every DP rank; only its leader node serves the API."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            roles={"agg": RoleConfig(args={"data-parallel-size": 16, "enable-expert-parallel": True})}
        )
        endpoint = Endpoint(
            mode="agg",
            index=0,
            nodes=("node0", "node1"),
            gpu_indices=frozenset(range(8)),
            gpus_per_node=8,
        )

        processes = backend.endpoints_to_processes([endpoint], frontend_type=frontend_type)

        assert [process.node for process in processes] == ["node0", "node1"]
        assert processes[0].http_port > 0
        assert processes[1].http_port == 0

    def test_direct_vllm_command_preserves_current_main_device_binding(self):
        """Direct vllm serve uses the public port and main's --device-ids binding."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend(
            roles={
                "agg": RoleConfig(
                    args={
                        "data-parallel-size": 4,
                        "enable-expert-parallel": True,
                    }
                )
            }
        )
        process = Process(
            node="node0",
            gpu_indices=frozenset(range(4)),
            sys_port=8081,
            http_port=0,
            endpoint_mode="agg",
            endpoint_index=0,
            node_rank=0,
        )
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.worker_model_arg = "/model"
        runtime.frontend_port = 9000
        runtime.network_interface = "eth0"

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(
                process=process,
                endpoint_processes=[process],
                runtime=runtime,
                frontend_type="vllm",
            )

        assert cmd[:3] == ["vllm", "serve", "/model"]
        assert cmd[cmd.index("--port") + 1] == "9000"
        assert cmd[cmd.index("--device-ids") + 1] == "0,1,2,3"
        assert "--request-plane" not in cmd
        assert "dynamo.vllm" not in cmd

    def test_vllm_router_can_use_environment_device_binding(self):
        """Stable vLLM builds can avoid the newer --device-ids CLI."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend(set_visible_devices=True, roles={"decode": RoleConfig(args={"tensor-parallel-size": 4})})
        process = Process(
            node="node0",
            gpu_indices=frozenset(range(4)),
            sys_port=8081,
            http_port=30123,
            endpoint_mode="decode",
            endpoint_index=0,
            node_rank=0,
        )
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.worker_model_arg = "/model"
        runtime.frontend_port = 8000

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(
                process=process,
                endpoint_processes=[process],
                runtime=runtime,
                frontend_type="vllm-router",
            )

        assert cmd[:3] == ["vllm", "serve", "/model"]
        assert "--device-ids" not in cmd
        assert backend.should_set_visible_devices()

    @pytest.mark.parametrize(
        ("mode", "role"),
        [("prefill", "kv_producer"), ("decode", "kv_consumer")],
    )
    def test_vllm_router_moriio_worker_uses_realized_slurm_topology(self, mode, role):
        """A MoRI-IO worker's connector config names the Router, its own address, and its allocated listeners."""
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.schema import RoleConfig
        from srtctl.core.topology import Process

        backend = VLLMBackend(
            connector="moriio",
            roles={("agg" if mode == "aggregated" else mode): RoleConfig(args={"tensor-parallel-size": 1})},
        )
        process = Process(
            node=f"{mode}-node",
            gpu_indices=frozenset({0}),
            sys_port=8081,
            http_port=6100,
            endpoint_mode=mode,
            endpoint_index=0,
            nixl_port=5400,
            moriio_handshake_port=40000,
            moriio_notify_port=41000,
        )
        runtime = SimpleNamespace(
            model_path=Path("Qwen/Qwen3-0.6B"),
            is_hf_model=True,
            worker_model_arg="Qwen/Qwen3-0.6B",
            frontend_port=8000,
            head_node_ip="10.20.30.40",
            network_interface="ib0",
        )

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.20.30.41") as resolve:
            cmd = backend.build_worker_command(
                process=process,
                endpoint_processes=[process],
                runtime=runtime,
                frontend_type="vllm-router",
            )

        assert (f"{mode}-node", "ib0") in [call.args for call in resolve.call_args_list]
        kv_config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
        assert kv_config == {
            "kv_connector": "MoRIIOConnector",
            "kv_role": role,
            "kv_connector_extra_config": {
                "proxy_ip": "10.20.30.40",
                "proxy_ping_port": "36367",
                "http_port": "6100",
                "host_ip": "10.20.30.41",
                "handshake_port": "40000",
                "notify_port": "41000",
                "read_mode": True,
            },
        }
        env = backend.get_process_environment(process)
        assert "VLLM_NIXL_SIDE_CHANNEL_PORT" not in env
        assert "VLLM_PORT" not in env

    def test_vllm_router_moriio_worker_needs_its_allocated_listeners(self):
        """A discovery worker built without the allocator's listeners is refused rather than given upstream defaults."""
        from pathlib import Path
        from types import SimpleNamespace

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend(connector="moriio")
        process = Process("prefill-node", frozenset({0}), 8081, 6100, "prefill", 0)
        runtime = SimpleNamespace(
            model_path=Path("/model"),
            is_hf_model=False,
            worker_model_arg="/model",
            frontend_port=8000,
            head_node_ip="10.0.0.1",
            network_interface=None,
        )

        with pytest.raises(ValueError, match="no MoRI-IO listeners"):
            backend.build_worker_command(process, [process], runtime, frontend_type="vllm-router")

    def test_direct_vllm_command_supports_vllm_rs_binary(self):
        """Direct vLLM can launch a managed-engine Rust frontend."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        vllm_rs = "/usr/local/lib/python3.12/dist-packages/vllm/vllm-rs"
        backend = VLLMBackend(
            vllm_serve_binary=vllm_rs,
            roles={
                "agg": RoleConfig(
                    args={
                        "tokenizer-mode": "hf",
                        "reasoning-parser": "auto",
                        "tool-call-parser": "auto",
                    }
                )
            },
        )
        process = Process(
            node="node0",
            gpu_indices=frozenset(range(4)),
            sys_port=8081,
            http_port=0,
            endpoint_mode="agg",
            endpoint_index=0,
            node_rank=0,
        )
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.worker_model_arg = "/model"
        runtime.frontend_port = 9000
        runtime.network_interface = "eth0"

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(
                process=process,
                endpoint_processes=[process],
                runtime=runtime,
                frontend_type="vllm",
            )

        assert cmd[:3] == [vllm_rs, "serve", "/model"]
        assert cmd[cmd.index("--reasoning-parser") + 1] == "auto"
        assert cmd[cmd.index("--tool-call-parser") + 1] == "auto"

    def test_vllm_serve_binary_schema_round_trip(self):
        """The direct serve executable can be configured from recipe YAML."""
        from srtctl.backends import VLLMBackend

        backend = VLLMBackend.Schema().load({"vllm_serve_binary": "vllm-rs"})

        assert backend.vllm_serve_binary == "vllm-rs"
        assert VLLMBackend.Schema().dump(backend)["vllm_serve_binary"] == "vllm-rs"

    def test_direct_vllm_command_keeps_iteration_profiler_config(self):
        """Direct vllm serve retains main's profiling-derived server option."""
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend(roles={"agg": RoleConfig(args={"tensor-parallel-size": 4})})
        process = Process(
            node="node0",
            gpu_indices=frozenset(range(4)),
            sys_port=8081,
            http_port=0,
            endpoint_mode="agg",
            endpoint_index=0,
            node_rank=0,
        )
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.frontend_port = 8000
        profiling = MagicMock(is_nsys=True, is_nsys_time=False, detailed_trace_annotation=False)
        profiling._get_phase_config.return_value = SimpleNamespace(
            start_step=10,
            stop_step=25,
            vllm_nsys_delay_iterations=10,
            vllm_nsys_max_iterations=15,
        )

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(
                process=process,
                endpoint_processes=[process],
                runtime=runtime,
                frontend_type="vllm",
                profiling=profiling,
            )

        profiler_config = json.loads(cmd[cmd.index("--profiler-config") + 1])
        assert profiler_config == {"profiler": "cuda", "delay_iterations": 10, "max_iterations": 15}

    def test_dp_per_gpu_mode_allocates_unique_ports_for_multiple_endpoints_per_node(self):
        """Legacy per-GPU endpoints sharing a node get distinct port ranges."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_gpu",
            roles={"decode": RoleConfig(args={"data-parallel-size": 4, "enable-expert-parallel": True})},
        )

        endpoints = [
            Endpoint(
                mode="decode",
                index=0,
                nodes=("node0",),
                gpu_indices=frozenset(range(4)),
                gpus_per_node=8,
            ),
            Endpoint(
                mode="decode",
                index=1,
                nodes=("node0",),
                gpu_indices=frozenset(range(4, 8)),
                gpus_per_node=8,
            ),
        ]

        processes = backend.endpoints_to_processes(endpoints)

        first_endpoint = [p for p in processes if p.endpoint_index == 0]
        second_endpoint = [p for p in processes if p.endpoint_index == 1]

        assert {p.dp_rpc_port for p in first_endpoint} == {VLLM_DATA_PARALLEL_RPC_PORT}
        assert {p.dp_rpc_port for p in second_endpoint} == {VLLM_DATA_PARALLEL_RPC_PORT + 1}
        assert {p.nixl_port for p in first_endpoint} == {VLLM_NIXL_PORT_BASE}
        assert {p.nixl_port for p in second_endpoint} == {VLLM_NIXL_PORT_BASE + 4}
        assert [p.node_rank for p in first_endpoint] == list(range(4))
        assert [p.node_rank for p in second_endpoint] == list(range(4))

    def test_dp_per_gpu_mode_command_includes_dp_flags(self):
        """Legacy per-GPU commands include per-rank DP flags instead of TP flags."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend(
            dp_launch_mode="per_gpu",
            roles={
                "prefill": RoleConfig(
                    args={
                        "data-parallel-size": 16,
                        "data-parallel-rpc-port": 13345,
                        "enable-expert-parallel": True,
                    }
                )
            },
        )

        # Create a process representing GPU 5 with dp_rank=5
        process = Process(
            node="node0",
            gpu_indices=frozenset([5]),
            sys_port=8081,
            http_port=0,
            endpoint_mode="prefill",
            endpoint_index=0,
            node_rank=5,  # dp_rank
        )

        # Create endpoint_processes spanning 2 nodes
        endpoint_processes = [
            Process(
                node="node0",
                gpu_indices=frozenset([i]),
                sys_port=8081 + i,
                http_port=0,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=i,
            )
            for i in range(8)
        ] + [
            Process(
                node="node1",
                gpu_indices=frozenset([i]),
                sys_port=8089 + i,
                http_port=0,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=8 + i,
            )
            for i in range(8)
        ]

        # Mock runtime context
        mock_runtime = MagicMock()
        mock_runtime.model_path = Path("/model")
        mock_runtime.is_hf_model = False

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(
                process=process,
                endpoint_processes=endpoint_processes,
                runtime=mock_runtime,
            )

        # Should include DP flags
        assert "--data-parallel-rank" in cmd
        assert "5" in cmd  # dp_rank = 5
        assert "--data-parallel-address" in cmd
        assert "10.0.0.1" in cmd
        assert "--data-parallel-rpc-port" in cmd
        assert "13345" in cmd
        assert "--data-parallel-size" in cmd
        assert "16" in cmd

        # Should NOT include TP multi-node flags
        assert "--master-addr" not in cmd
        assert "--nnodes" not in cmd
        assert "--node-rank" not in cmd
        assert "--headless" not in cmd

    def test_dp_per_node_hybrid_command_targets_local_rank_range(self):
        """Hybrid per-node DP exposes the local rank range without headless."""
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={
                "decode": RoleConfig(
                    args={
                        "data-parallel-size": 8,
                        "data-parallel-size-local": 99,
                        "data-parallel-start-rank": 99,
                        "data-parallel-rpc-port": 13345,
                        "data-parallel-hybrid-lb": True,
                        "enable-expert-parallel": True,
                    }
                )
            },
        )
        leader = Process(
            node="node0",
            gpu_indices=frozenset(range(4)),
            sys_port=8081,
            http_port=6100,
            endpoint_mode="decode",
            endpoint_index=0,
            node_rank=0,
            dp_rpc_port=VLLM_DATA_PARALLEL_RPC_PORT,
        )
        process = Process(
            node="node1",
            gpu_indices=frozenset(range(4)),
            sys_port=8082,
            http_port=6100,
            endpoint_mode="decode",
            endpoint_index=0,
            node_rank=4,
            dp_rpc_port=VLLM_DATA_PARALLEL_RPC_PORT,
        )
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.request_plane = "tcp"

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(process, [leader, process], runtime)

        assert cmd.count("--data-parallel-hybrid-lb") == 1
        assert cmd.count("--data-parallel-size-local") == 1
        assert cmd.count("--data-parallel-start-rank") == 1
        assert cmd[cmd.index("--data-parallel-size-local") + 1] == "4"
        assert cmd[cmd.index("--data-parallel-start-rank") + 1] == "4"
        assert cmd[cmd.index("--data-parallel-rpc-port") + 1] == str(VLLM_DATA_PARALLEL_RPC_PORT)
        assert "--data-parallel-rank" not in cmd
        assert "--headless" not in cmd

    def test_dp_per_node_hybrid_command_divides_local_size_by_tp(self):
        """--data-parallel-size-local is DP ranks, not GPU count."""
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={
                "decode": RoleConfig(
                    args={
                        "data-parallel-size": 4,
                        "tensor-parallel-size": 4,
                        "enable-expert-parallel": True,
                    }
                )
            },
        )
        leader = Process(
            node="node0",
            gpu_indices=frozenset(range(4)),
            sys_port=8081,
            http_port=6100,
            endpoint_mode="decode",
            endpoint_index=0,
            node_rank=0,
            dp_rpc_port=VLLM_DATA_PARALLEL_RPC_PORT,
        )
        process = Process(
            node="node1",
            gpu_indices=frozenset(range(4)),
            sys_port=8082,
            http_port=6100,
            endpoint_mode="decode",
            endpoint_index=0,
            node_rank=1,
            dp_rpc_port=VLLM_DATA_PARALLEL_RPC_PORT,
        )
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.request_plane = "tcp"

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(process, [leader, process], runtime)

        assert cmd[cmd.index("--data-parallel-size-local") + 1] == "1"
        assert cmd[cmd.index("--data-parallel-start-rank") + 1] == "1"
        assert cmd[cmd.index("--tensor-parallel-size") + 1] == "4"

    def test_dp_per_node_forces_hybrid_lb_for_follower(self):
        """Per-node DP keeps every node process registered with Dynamo."""
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={"decode": RoleConfig(args={"data-parallel-size": 8, "data_parallel_hybrid_lb": False})},
        )
        leader = Process(
            node="node0",
            gpu_indices=frozenset(range(4)),
            sys_port=8081,
            http_port=6100,
            endpoint_mode="decode",
            endpoint_index=0,
            node_rank=0,
        )
        process = Process(
            node="node1",
            gpu_indices=frozenset(range(4)),
            sys_port=8082,
            http_port=6100,
            endpoint_mode="decode",
            endpoint_index=0,
            node_rank=4,
        )
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.request_plane = "tcp"

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(process, [leader, process], runtime)

        assert "--data-parallel-size-local" in cmd
        assert "--data-parallel-start-rank" in cmd
        assert cmd.count("--data-parallel-hybrid-lb") == 1
        assert "--headless" not in cmd

    def test_dp_per_node_uses_local_dp_rank_for_dp4_tp4(self):
        """DP4 x TP4 on four-GPU nodes launches one local DP rank per process."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={"agg": RoleConfig(args={"data-parallel-size": 4, "tensor-parallel-size": 4})},
        )
        endpoint = Endpoint(
            mode="agg",
            index=0,
            nodes=("node0", "node1", "node2", "node3"),
            gpu_indices=frozenset(range(4)),
            gpus_per_node=4,
        )
        processes = backend.endpoints_to_processes([endpoint])
        runtime = MagicMock(
            model_path=Path("/model"), is_hf_model=False, worker_model_arg="/model", request_plane="tcp"
        )

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            commands = [backend.build_worker_command(process, processes, runtime) for process in processes]

        assert [process.node_rank for process in processes] == [0, 1, 2, 3]
        assert [cmd[cmd.index("--data-parallel-size-local") + 1] for cmd in commands] == ["1"] * 4
        assert [cmd[cmd.index("--data-parallel-start-rank") + 1] for cmd in commands] == ["0", "1", "2", "3"]
        assert all("--data-parallel-hybrid-lb" in cmd for cmd in commands)
        assert all("--nnodes" not in cmd and "--headless" not in cmd for cmd in commands)

    def test_dp_per_node_uses_multinode_rendezvous_for_dp2_tp8(self):
        """DP2 x TP8 on four-GPU nodes automatically selects cross-node TP."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={"agg": RoleConfig(args={"data-parallel-size": 2, "tensor-parallel-size": 8})},
        )
        endpoint = Endpoint(
            mode="agg",
            index=0,
            nodes=("node0", "node1", "node2", "node3"),
            gpu_indices=frozenset(range(4)),
            gpus_per_node=4,
        )
        processes = backend.endpoints_to_processes([endpoint])
        runtime = MagicMock(
            model_path=Path("/model"), is_hf_model=False, worker_model_arg="/model", request_plane="tcp"
        )

        with patch("srtctl.core.slurm.get_hostname_ip", side_effect=lambda node: f"10.0.0.{int(node[-1]) + 1}"):
            commands = [backend.build_worker_command(process, processes, runtime) for process in processes]

        assert [process.node_rank for process in processes] == [0, 1, 2, 3]
        assert [cmd[cmd.index("--master-addr") + 1] for cmd in commands] == ["10.0.0.1"] * 4
        assert [cmd[cmd.index("--nnodes") + 1] for cmd in commands] == ["4"] * 4
        assert ["--headless" in cmd for cmd in commands] == [False, True, True, True]
        assert all("--data-parallel-size-local" not in cmd for cmd in commands)

    @pytest.mark.parametrize(
        ("dp_size", "tp_size", "pp_size", "node_count"),
        [
            (8, 8, 1, 16),
            (2, 8, 1, 4),
            (4, 16, 1, 16),
            (2, 4, 2, 4),
        ],
    )
    def test_dp_per_node_supports_regular_cross_node_topologies(self, dp_size, tp_size, pp_size, node_count):
        """Topology-aware per_node accepts regular DP x TP x PP layouts."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={
                "agg": RoleConfig(
                    args={
                        "data-parallel-size": dp_size,
                        "tensor-parallel-size": tp_size,
                        "pipeline-parallel-size": pp_size,
                    }
                )
            },
        )
        endpoint = Endpoint(
            mode="agg",
            index=0,
            nodes=tuple(f"node{rank}" for rank in range(node_count)),
            gpu_indices=frozenset(range(4)),
            gpus_per_node=4,
        )

        processes = backend.endpoints_to_processes([endpoint])

        assert len(processes) == node_count
        assert [process.node_rank for process in processes] == list(range(node_count))

    def test_dp_per_node_accounts_for_pipeline_parallel_size(self):
        """The local DP-rank count divides node GPUs by TP x PP."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode="per_node",
            roles={
                "agg": RoleConfig(
                    args={
                        "data-parallel-size": 2,
                        "tensor-parallel-size": 2,
                        "pipeline-parallel-size": 2,
                    }
                )
            },
        )
        endpoint = Endpoint(
            mode="agg",
            index=0,
            nodes=("node0", "node1"),
            gpu_indices=frozenset(range(4)),
            gpus_per_node=4,
        )
        processes = backend.endpoints_to_processes([endpoint])
        runtime = MagicMock(
            model_path=Path("/model"), is_hf_model=False, worker_model_arg="/model", request_plane="tcp"
        )

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            commands = [backend.build_worker_command(process, processes, runtime) for process in processes]

        assert [process.node_rank for process in processes] == [0, 1]
        assert [cmd[cmd.index("--data-parallel-size-local") + 1] for cmd in commands] == ["1", "1"]

    def test_standard_tp_mode_still_works(self):
        """Test that standard TP mode (no DP) still creates per-node processes."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Endpoint

        # No data-parallel-size set = standard TP mode
        backend = VLLMBackend(roles={"prefill": RoleConfig(args={"tensor-parallel-size": 16})})

        # Create an endpoint spanning 2 nodes
        endpoint = Endpoint(
            mode="prefill",
            index=0,
            nodes=("node0", "node1"),
            gpu_indices=frozenset(range(8)),
            gpus_per_node=8,
        )

        processes = backend.endpoints_to_processes([endpoint])

        # Should create 2 processes (1 per node), not 16 (1 per GPU)
        assert len(processes) == 2
        assert processes[0].node == "node0"
        assert processes[1].node == "node1"

        # Each process should have 8 GPUs
        assert len(processes[0].gpu_indices) == 8
        assert len(processes[1].gpu_indices) == 8

    def test_vllm_get_process_environment(self):
        """Test vLLM sets port environment variables from process."""
        from unittest.mock import patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend()

        # Process with ports set
        process = Process(
            node="node0",
            gpu_indices=frozenset([0]),
            sys_port=8081,
            http_port=30000,
            endpoint_mode="prefill",
            endpoint_index=0,
            node_rank=0,
            kv_events_port=5550,
            nixl_port=6550,
        )

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            env = backend.get_process_environment(process)

        assert env["DYN_VLLM_KV_EVENT_PORT"] == "5550"
        assert env["VLLM_NIXL_SIDE_CHANNEL_PORT"] == "6550"
        assert env["VLLM_NIXL_SIDE_CHANNEL_HOST"] == "10.0.0.1"

    def test_vllm_get_process_environment_none_ports(self):
        """Test vLLM handles None ports gracefully."""
        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend()

        process = Process(
            node="node0",
            gpu_indices=frozenset([0]),
            sys_port=8081,
            http_port=30000,
            endpoint_mode="prefill",
            endpoint_index=0,
            node_rank=0,
            kv_events_port=None,
            nixl_port=None,
        )

        env = backend.get_process_environment(process)

        assert "DYN_VLLM_KV_EVENT_PORT" not in env
        assert "VLLM_NIXL_SIDE_CHANNEL_PORT" not in env
        assert "VLLM_NIXL_SIDE_CHANNEL_HOST" not in env

    def test_vllm_kv_events_config_global_bool(self):
        """Test kv_events_config=True enables prefill+decode with vLLM defaults."""
        from srtctl.backends import VLLMBackend

        config = VLLMBackend(roles={"prefill": RoleConfig(kv_events=True), "decode": RoleConfig(kv_events=True)})

        assert config.get_kv_events_config_for_mode("prefill") == {
            "publisher": "zmq",
            "topic": "kv-events",
            "enable_kv_cache_events": True,
        }
        assert config.get_kv_events_config_for_mode("decode") == {
            "publisher": "zmq",
            "topic": "kv-events",
            "enable_kv_cache_events": True,
        }
        assert config.get_kv_events_config_for_mode("agg") is None

    def test_vllm_kv_events_config_custom_settings(self):
        """Test kv_events_config per-mode settings merge with vLLM defaults."""
        from srtctl.backends import VLLMBackend

        config = VLLMBackend(
            roles={
                "prefill": RoleConfig(kv_events={"topic": "prefill-events"}),
                "decode": RoleConfig(kv_events={"publisher": "custom", "topic": "decode-events"}),
            }
        )

        prefill_cfg = config.get_kv_events_config_for_mode("prefill")
        assert prefill_cfg["publisher"] == "zmq"
        assert prefill_cfg["topic"] == "prefill-events"
        assert prefill_cfg["enable_kv_cache_events"] is True

        decode_cfg = config.get_kv_events_config_for_mode("decode")
        assert decode_cfg["publisher"] == "custom"
        assert decode_cfg["topic"] == "decode-events"
        assert decode_cfg["enable_kv_cache_events"] is True

    def test_vllm_command_includes_kv_events_config_with_allocated_port(self):
        """Test vLLM command injects --kv-events-config with the worker port."""
        from pathlib import Path
        from unittest.mock import MagicMock

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend(roles={"prefill": RoleConfig(kv_events=True), "decode": RoleConfig(kv_events=True)})
        process = Process(
            node="node0",
            gpu_indices=frozenset([0]),
            sys_port=8081,
            http_port=30000,
            endpoint_mode="prefill",
            endpoint_index=0,
            node_rank=0,
            kv_events_port=5550,
        )
        mock_runtime = MagicMock()
        mock_runtime.model_path = Path("/model")
        mock_runtime.is_hf_model = False

        cmd = backend.build_worker_command(
            process=process,
            endpoint_processes=[process],
            runtime=mock_runtime,
        )

        flag_index = cmd.index("--kv-events-config")
        kv_cfg = json.loads(cmd[flag_index + 1])
        assert kv_cfg == {
            "publisher": "zmq",
            "topic": "kv-events",
            "enable_kv_cache_events": True,
            "endpoint": "tcp://*:5550",
        }

    @pytest.mark.parametrize("mode", ["agg", "prefill"])
    def test_vllm_sidecar_command_binds_kv_events_publisher(self, mode):
        """The Dynamo sidecar path binds vLLM's KV-event publisher, as the plain path does.

        vLLM's ZmqEventPublisher binds only wildcard endpoints and connects to explicit hosts, and
        the sidecar connects to the endpoint the engine reports. With the worker's own IP in the
        endpoint, both ends connect and no KV event is ever delivered.
        """
        import shlex
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.schema import DynamoConfig
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(roles={mode: RoleConfig(kv_events=True)})
        endpoint = Endpoint(mode, 0, ("node0",), frozenset({0}))
        processes = backend.endpoints_to_processes([endpoint], frontend_type="dynamo", dynamo_sidecar=True)
        assert processes[0].kv_events_port is not None
        runtime = MagicMock(model_path=Path("/model"), is_hf_model=False, worker_model_arg="/model", frontend_port=9000)
        runtime.dynamo = DynamoConfig(sidecar=True)

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.7"):
            command = backend.build_worker_command(
                process=processes[0], endpoint_processes=processes, runtime=runtime, frontend_type="dynamo"
            )

        engine = shlex.split(
            next(line.removesuffix(" &") for line in command[2].splitlines() if line.startswith("vllm-rs serve "))
        )
        kv_cfg = json.loads(engine[engine.index("--kv-events-config") + 1])
        assert kv_cfg["endpoint"] == f"tcp://*:{processes[0].kv_events_port}"

    def test_tp_mode_command_includes_multinode_flags(self):
        """Test standard TP mode includes multi-node coordination flags."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        # Standard TP mode (no data-parallel-size)
        backend = VLLMBackend(roles={"prefill": RoleConfig(args={"tensor-parallel-size": 16})})

        # Non-leader process (node_rank=1)
        process = Process(
            node="node1",
            gpu_indices=frozenset(range(8)),
            sys_port=8082,
            http_port=0,
            endpoint_mode="prefill",
            endpoint_index=0,
            node_rank=1,
        )

        # Endpoint spans 2 nodes
        endpoint_processes = [
            Process(
                node="node0",
                gpu_indices=frozenset(range(8)),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=0,
            ),
            Process(
                node="node1",
                gpu_indices=frozenset(range(8)),
                sys_port=8082,
                http_port=0,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=1,
            ),
        ]

        mock_runtime = MagicMock()
        mock_runtime.model_path = Path("/model")
        mock_runtime.is_hf_model = False

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(
                process=process,
                endpoint_processes=endpoint_processes,
                runtime=mock_runtime,
            )

        # Should include TP multi-node flags
        assert "--master-addr" in cmd
        assert "10.0.0.1" in cmd
        assert "--nnodes" in cmd
        assert "2" in cmd
        assert "--node-rank" in cmd
        # node_rank is determined by position in endpoint_nodes, not process.node_rank
        assert "1" in cmd  # This is node1
        assert "--headless" in cmd  # Non-leader should be headless

        # Should NOT include DP flags
        assert "--data-parallel-rank" not in cmd
        assert "--data-parallel-address" not in cmd

    def test_tp_mode_leader_not_headless(self):
        """Test TP mode leader (node_rank=0) does not get --headless flag."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        backend = VLLMBackend(roles={"prefill": RoleConfig(args={"tensor-parallel-size": 16})})

        # Leader process (node_rank=0)
        process = Process(
            node="node0",
            gpu_indices=frozenset(range(8)),
            sys_port=8081,
            http_port=30000,
            endpoint_mode="prefill",
            endpoint_index=0,
            node_rank=0,
        )

        endpoint_processes = [
            process,
            Process(
                node="node1",
                gpu_indices=frozenset(range(8)),
                sys_port=8082,
                http_port=0,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=1,
            ),
        ]

        mock_runtime = MagicMock()
        mock_runtime.model_path = Path("/model")
        mock_runtime.is_hf_model = False

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(
                process=process,
                endpoint_processes=endpoint_processes,
                runtime=mock_runtime,
            )

        # Leader should NOT be headless
        assert "--headless" not in cmd
        # But should still have multi-node flags
        assert "--master-addr" in cmd
        assert "--nnodes" in cmd

    # =========================================================================
    # Connector → --kv-transfer-config tests (dynamo 1.0.0+)
    # =========================================================================

    def _build_cmd_with_connector(self, connector, mode="agg", mode_connector=None):
        """Helper: build a vLLM worker command with the given connector setting."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend
        from srtctl.core.topology import Process

        mode_config: dict = {}
        if mode_connector is not None:
            mode_config["connector"] = mode_connector

        from srtctl.core.schema import RoleConfig

        backend = VLLMBackend(connector=connector, roles={mode: RoleConfig(args=mode_config)})

        process = Process(
            node="node0",
            gpu_indices=frozenset([0, 1, 2, 3]),
            sys_port=8081,
            http_port=30000,
            endpoint_mode=mode,
            endpoint_index=0,
            node_rank=0,
        )

        mock_runtime = MagicMock()
        mock_runtime.model_path = Path("/model")
        mock_runtime.is_hf_model = False

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            return backend.build_worker_command(
                process=process,
                endpoint_processes=[process],
                runtime=mock_runtime,
            )

    def test_connector_nixl_generates_kv_transfer_config(self):
        """connector: nixl → --kv-transfer-config with NixlConnector JSON."""
        import json

        cmd = self._build_cmd_with_connector("nixl")
        assert "--kv-transfer-config" in cmd
        assert "--connector" not in cmd
        idx = cmd.index("--kv-transfer-config")
        cfg = json.loads(cmd[idx + 1])
        assert cfg["kv_connector"] == "NixlConnector"
        assert cfg["kv_role"] == "kv_both"

    def test_connector_lmcache_generates_kv_transfer_config(self):
        """connector: lmcache → --kv-transfer-config with LMCacheConnectorV1 JSON."""
        import json

        cmd = self._build_cmd_with_connector("lmcache")
        idx = cmd.index("--kv-transfer-config")
        cfg = json.loads(cmd[idx + 1])
        assert cfg["kv_connector"] == "LMCacheConnectorV1"

    def test_connector_custom_json_passthrough(self):
        """connector set to a raw JSON string is passed through as-is."""

        custom = '{"kv_connector":"MyCustomConnector","kv_role":"kv_both"}'
        cmd = self._build_cmd_with_connector(custom)
        idx = cmd.index("--kv-transfer-config")
        assert cmd[idx + 1] == custom

    def test_connector_null_skips_flag(self):
        """connector: null should not emit --kv-transfer-config."""
        cmd = self._build_cmd_with_connector(None)
        assert "--kv-transfer-config" not in cmd
        assert "--connector" not in cmd

    def test_connector_none_string_skips_flag(self):
        """connector: 'none' should not emit --kv-transfer-config."""
        cmd = self._build_cmd_with_connector("none")
        assert "--kv-transfer-config" not in cmd

    def test_connector_kvbm_generates_kv_transfer_config(self):
        """connector: kvbm → --kv-transfer-config with DynamoConnector JSON."""
        import json

        cmd = self._build_cmd_with_connector("kvbm")
        idx = cmd.index("--kv-transfer-config")
        cfg = json.loads(cmd[idx + 1])
        assert cfg["kv_connector"] == "DynamoConnector"
        assert cfg["kv_connector_module_path"] == "kvbm.vllm_integration.connector"

    def test_mode_connector_overrides_default(self):
        """Per-mode connector override takes precedence over default."""
        import json

        cmd = self._build_cmd_with_connector("nixl", mode="agg", mode_connector="lmcache")
        idx = cmd.index("--kv-transfer-config")
        cfg = json.loads(cmd[idx + 1])
        assert cfg["kv_connector"] == "LMCacheConnectorV1"

    def test_disaggregation_mode_flag_for_prefill(self):
        """Prefill mode emits --disaggregation-mode prefill (not --is-prefill-worker)."""
        cmd = self._build_cmd_with_connector("nixl", mode="prefill")
        assert "--disaggregation-mode" in cmd
        idx = cmd.index("--disaggregation-mode")
        assert cmd[idx + 1] == "prefill"
        assert "--is-prefill-worker" not in cmd

    def test_disaggregation_mode_flag_for_decode(self):
        """Decode mode emits --disaggregation-mode decode (not --is-decode-worker)."""
        cmd = self._build_cmd_with_connector("nixl", mode="decode")
        assert "--disaggregation-mode" in cmd
        idx = cmd.index("--disaggregation-mode")
        assert cmd[idx + 1] == "decode"
        assert "--is-decode-worker" not in cmd

    def test_agg_mode_no_disaggregation_flag(self):
        """Aggregated mode should not emit any disaggregation flag."""
        cmd = self._build_cmd_with_connector("nixl", mode="agg")
        assert "--disaggregation-mode" not in cmd
        assert "--is-prefill-worker" not in cmd
        assert "--is-decode-worker" not in cmd


class TestHuggingFaceModelSupport:
    """Tests for HuggingFace model (hf:prefix) support across all backends."""

    @staticmethod
    def _make_process(mode="agg"):
        from srtctl.core.topology import Process

        return Process(
            node="node0",
            gpu_indices=frozenset([0, 1, 2, 3]),
            sys_port=8081,
            http_port=30000,
            endpoint_mode=mode,
            endpoint_index=0,
            node_rank=0,
        )

    @staticmethod
    def _make_runtime(*, is_hf: bool):
        from pathlib import Path
        from unittest.mock import MagicMock

        runtime = MagicMock()
        if is_hf:
            runtime.model_path = Path("facebook/opt-125m")
            runtime.is_hf_model = True
        else:
            runtime.model_path = Path("/models/my-model")
            runtime.is_hf_model = False
        # build_worker_command reads runtime.worker_model_arg (a real
        # RuntimeContext property); the mock must provide it. No staging here.
        runtime.worker_model_arg = str(runtime.model_path) if is_hf else "/model"
        return runtime

    # --- vLLM ---

    def test_vllm_hf_model_uses_model_id(self):
        """vLLM passes HF model ID when is_hf_model=True."""
        from unittest.mock import patch

        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(connector=None)
        process = self._make_process()
        runtime = self._make_runtime(is_hf=True)

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        idx = cmd.index("--model")
        assert cmd[idx + 1] == "facebook/opt-125m"

    def test_vllm_local_model_uses_container_mount(self):
        """vLLM passes /model when is_hf_model=False."""
        from unittest.mock import patch

        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(connector=None)
        process = self._make_process()
        runtime = self._make_runtime(is_hf=False)

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        idx = cmd.index("--model")
        assert cmd[idx + 1] == "/model"

    def test_vllm_uses_resolved_worker_model_path(self):
        from unittest.mock import patch

        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(connector=None)
        process = self._make_process()
        runtime = self._make_runtime(is_hf=False)
        runtime.worker_model_arg = "/srtctl-model-cache/snapshots/revision"

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        assert cmd[cmd.index("--model") + 1] == "/srtctl-model-cache/snapshots/revision"

    # --- SGLang ---

    def test_sglang_hf_model_uses_model_id(self):
        """SGLang passes HF model ID when is_hf_model=True."""
        from unittest.mock import patch

        from srtctl.backends import SGLangBackend

        backend = SGLangBackend()
        process = self._make_process()
        runtime = self._make_runtime(is_hf=True)

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        idx = cmd.index("--model-path")
        assert cmd[idx + 1] == "facebook/opt-125m"

    def test_sglang_local_model_uses_container_mount(self):
        """SGLang passes /model when is_hf_model=False."""
        from unittest.mock import patch

        from srtctl.backends import SGLangBackend

        backend = SGLangBackend()
        process = self._make_process()
        runtime = self._make_runtime(is_hf=False)

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        idx = cmd.index("--model-path")
        assert cmd[idx + 1] == "/model"

    def test_sglang_model_path_not_duplicated_from_config(self):
        """SGLang does not duplicate --model-path when user provides it in sglang_config."""
        from unittest.mock import patch

        from srtctl.backends import SGLangBackend

        backend = SGLangBackend(roles={"agg": RoleConfig(args={"model-path": "/custom/model"})})
        process = self._make_process()
        runtime = self._make_runtime(is_hf=False)

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        count = cmd.count("--model-path")
        assert count == 1, f"--model-path appears {count} times: {cmd}"

    def test_sglang_served_model_name_not_duplicated(self):
        """SGLang does not duplicate --served-model-name when user provides it in sglang_config."""
        from unittest.mock import patch

        from srtctl.backends import SGLangBackend

        backend = SGLangBackend(roles={"agg": RoleConfig(args={"served-model-name": "MyModel"})})
        process = self._make_process()
        runtime = self._make_runtime(is_hf=False)

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        count = cmd.count("--served-model-name")
        assert count == 1, f"--served-model-name appears {count} times: {cmd}"

    # --- TRTLLM ---

    def test_trtllm_hf_model_uses_model_id(self):
        """TRTLLM passes HF model ID when is_hf_model=True."""
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend()
        process = self._make_process()
        runtime = self._make_runtime(is_hf=True)
        runtime.log_dir = Path("/tmp/test-logs")

        with (
            patch("pathlib.Path.write_text"),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        idx = cmd.index("--model-path")
        assert cmd[idx + 1] == "facebook/opt-125m"

    def test_trtllm_local_model_uses_container_mount(self):
        """TRTLLM passes /model when is_hf_model=False."""
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend()
        process = self._make_process()
        runtime = self._make_runtime(is_hf=False)
        runtime.log_dir = Path("/tmp/test-logs")

        with (
            patch("pathlib.Path.write_text"),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        idx = cmd.index("--model-path")
        assert cmd[idx + 1] == "/model"

    @pytest.mark.parametrize(
        ("gpu_type", "default_bind"),
        [
            (None, False),
            ("", False),
            ("h100", False),
            ("gb200", True),
            ("gb300", True),
            ("vrnvl72", True),
        ],
    )
    @pytest.mark.parametrize("mode", ["prefill", "decode", "agg"])
    def test_trtllm_numa_memory_bind_none_follows_gpu_type_default(self, gpu_type, default_bind, mode):
        """Default memory binding applies only to supported prefill/decode workers."""
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend()
        process = self._make_process(mode=mode)
        runtime = self._make_runtime(is_hf=False)
        runtime.log_dir = Path("/tmp/test-logs")
        runtime.gpu_type = gpu_type

        with (
            patch("pathlib.Path.write_text"),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        if default_bind and mode != "agg":
            assert cmd[:3] == ["numactl", "-m", "0,1"]
        else:
            assert "numactl" not in cmd

    def test_trtllm_numa_memory_bind_true_forces_numactl(self):
        """numa_memory_bind=True forces numactl even without default memory binding."""
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend(numa_memory_bind=True)
        process = self._make_process(mode="prefill")
        runtime = self._make_runtime(is_hf=False)
        runtime.log_dir = Path("/tmp/test-logs")
        runtime.gpu_type = "h100"

        with (
            patch("pathlib.Path.write_text"),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        assert cmd[:3] == ["numactl", "-m", "0,1"]

    @pytest.mark.parametrize("gpu_type", ["gb200", "gb300", "vrnvl72"])
    def test_trtllm_numa_memory_bind_false_disables_numactl(self, gpu_type):
        """numa_memory_bind=False disables even the default GPU memory binding."""
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend(numa_memory_bind=False)
        process = self._make_process(mode="prefill")
        runtime = self._make_runtime(is_hf=False)
        runtime.log_dir = Path("/tmp/test-logs")
        runtime.gpu_type = gpu_type

        with (
            patch("pathlib.Path.write_text"),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        assert "numactl" not in cmd

    @pytest.mark.parametrize("gpu_type", ["h100", "vrnvl72"])
    def test_trtllm_numa_memory_bind_true_applies_to_agg_mode(self, gpu_type):
        """numa_memory_bind=True also wraps aggregated-mode workers with numactl."""
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend(numa_memory_bind=True)
        process = self._make_process(mode="agg")
        runtime = self._make_runtime(is_hf=False)
        runtime.log_dir = Path("/tmp/test-logs")
        runtime.gpu_type = gpu_type

        with (
            patch("pathlib.Path.write_text"),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        assert cmd[:3] == ["numactl", "-m", "0,1"]

    @pytest.mark.parametrize(
        ("memory_bind", "gpu_type", "mode", "expected_policy", "frontend_type"),
        [
            (None, "gb200", "decode", "0,1", "dynamo"),
            (None, "gb300", "prefill", "0,1", "trtllm_serve"),
            (None, "vrnvl72", "prefill", "0,1", "dynamo"),
            (None, "h100", "decode", None, "dynamo"),
            (None, "gb200", "agg", None, "dynamo"),
            (True, "h100", "agg", "0,1", "trtllm_serve"),
            (False, "gb200", "decode", None, "dynamo"),
            ("local", "gb200", "decode", "local", "dynamo"),
            ("local", "h100", "agg", "local", "trtllm_serve"),
            ("preferred", "gb300", "decode", "preferred", "trtllm_serve"),
            ("preferred", "h100", "agg", "preferred", "dynamo"),
        ],
    )
    def test_trtllm_numa_cpu_bind_selects_memory_policy(
        self, memory_bind, gpu_type, mode, expected_policy, frontend_type
    ):
        """CPU binding preserves old policies; only local and preferred modes set memory in the wrapper."""
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend(numa_cpu_bind=True, numa_memory_bind=memory_bind)
        process = self._make_process(mode=mode)
        runtime = self._make_runtime(is_hf=False)
        runtime.log_dir = Path("/tmp/test-logs")
        runtime.gpu_type = gpu_type

        with (
            patch("pathlib.Path.write_text"),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            cmd = backend.build_worker_command(
                process=process,
                endpoint_processes=[process],
                runtime=runtime,
                frontend_type=frontend_type,
                nsys_prefix=["nsys", "profile"],
            )

        prefix = ["bash", "/configs/numa_cpu_bind.sh"]
        if expected_policy == "local":
            prefix.append("--bind-memory")
        elif expected_policy == "preferred":
            prefix.append("--prefer-memory")
        prefix.extend(["nsys", "profile"])
        if expected_policy == "0,1":
            prefix.extend(["numactl", "-m", "0,1"])
        prefix.append("trtllm-llmapi-launch")
        assert cmd[: len(prefix)] == prefix
        assert ("numactl" in cmd) is (expected_policy == "0,1")

        # Preserve the launch CPU mask under every memory policy.
        env = backend.get_environment_for_mode(mode)
        assert env["TLLM_NUMA_AWARE_WORKER_AFFINITY"] == "0"

    def test_trtllm_numa_cpu_bind_wraps_prefill_command(self):
        """numa_cpu_bind=True wraps prefill commands with configs/numa_cpu_bind.sh too."""
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend(numa_cpu_bind=True)
        process = self._make_process(mode="prefill")
        runtime = self._make_runtime(is_hf=False)
        runtime.log_dir = Path("/tmp/test-logs")
        runtime.gpu_type = "gb200"

        with (
            patch("pathlib.Path.write_text"),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        assert cmd[:2] == ["bash", "/configs/numa_cpu_bind.sh"]

        prefill_env = backend.get_environment_for_mode("prefill")
        assert prefill_env["TLLM_NUMA_AWARE_WORKER_AFFINITY"] == "0"

    def test_trtllm_numa_cpu_bind_wraps_agg_command(self):
        """numa_cpu_bind=True wraps aggregated-mode commands too."""
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend(numa_cpu_bind=True)
        process = self._make_process(mode="agg")
        runtime = self._make_runtime(is_hf=False)
        runtime.log_dir = Path("/tmp/test-logs")
        runtime.gpu_type = "gb200"

        with (
            patch("pathlib.Path.write_text"),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        assert cmd[:2] == ["bash", "/configs/numa_cpu_bind.sh"]

        agg_env = backend.get_environment_for_mode("agg")
        assert agg_env["TLLM_NUMA_AWARE_WORKER_AFFINITY"] == "0"

    def test_trtllm_numa_cpu_bind_false_leaves_decode_command_unwrapped(self):
        """numa_cpu_bind=False (default) does not wrap the decode command."""
        from pathlib import Path
        from unittest.mock import patch

        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend()
        process = self._make_process(mode="decode")
        runtime = self._make_runtime(is_hf=False)
        runtime.log_dir = Path("/tmp/test-logs")
        runtime.gpu_type = "gb200"

        with (
            patch("pathlib.Path.write_text"),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            cmd = backend.build_worker_command(process=process, endpoint_processes=[process], runtime=runtime)

        assert "bash" not in cmd
        decode_env = backend.get_environment_for_mode("decode")
        assert "TLLM_NUMA_AWARE_WORKER_AFFINITY" not in decode_env
        assert "NUMA_CPU_BIND_RANGES" not in decode_env

    @pytest.mark.parametrize("memory_bind", [None, True, False, "local", "preferred"])
    @pytest.mark.parametrize("override", ["0", "1"])
    def test_trtllm_numa_cpu_bind_keeps_role_worker_affinity(self, memory_bind, override):
        """Explicit worker affinity passes through unchanged under every memory policy."""
        from srtctl.backends import TRTLLMBackend

        backend = TRTLLMBackend(
            roles={
                "prefill": RoleConfig(env={"TLLM_NUMA_AWARE_WORKER_AFFINITY": override}),
                "decode": RoleConfig(),
            },
            numa_cpu_bind=True,
            numa_memory_bind=memory_bind,
        )

        assert backend.get_environment_for_mode("prefill")["TLLM_NUMA_AWARE_WORKER_AFFINITY"] == override
        assert backend.get_environment_for_mode("decode")["TLLM_NUMA_AWARE_WORKER_AFFINITY"] == "0"


class TestInfmaxWorkspaceMount:
    """Test that INFMAX_WORKSPACE env var creates a container mount."""

    def test_infmax_workspace_mount_added(self, tmp_path):
        """RuntimeContext includes /infmax-workspace mount when env var is set."""
        import os
        import subprocess
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.core.runtime import RuntimeContext
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        model_path = tmp_path / "model"
        model_path.mkdir()
        container_path = tmp_path / "container.sqsh"
        container_path.touch()

        slurm_env = {
            "SLURM_JOB_ID": "12345",
            "SLURM_JOBID": "12345",
            "SLURM_NODELIST": "gpu-[01-02]",
            "SLURM_JOB_NUM_NODES": "2",
            "SRTCTL_SOURCE_DIR": str(Path(__file__).parent.parent),
            "INFMAX_WORKSPACE": "/actions/runner/workspace",
        }

        def mock_scontrol(cmd, **kwargs):
            if cmd[0] == "scontrol" and "hostnames" in cmd:
                result = MagicMock()
                result.stdout = "gpu-01\ngpu-02"
                result.returncode = 0
                return result
            raise subprocess.CalledProcessError(1, cmd)

        with (
            patch.dict(os.environ, slurm_env),
            patch("subprocess.run", mock_scontrol),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            config = SrtConfig(
                name="test",
                model=ModelConfig(
                    path=str(model_path),
                    container=str(container_path),
                    precision="fp8",
                ),
                resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
                roles={"prefill": RoleConfig(nodes=1), "decode": RoleConfig(nodes=1)},
            )
            runtime = RuntimeContext.from_config(config, job_id="12345", log_dir_base=tmp_path)

            assert Path("/infmax-workspace") in runtime.container_mounts.values()

    def test_infmax_workspace_mount_not_added_without_env(self, tmp_path):
        """RuntimeContext does not include /infmax-workspace without env var."""
        import os
        import subprocess
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.core.runtime import RuntimeContext
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        model_path = tmp_path / "model"
        model_path.mkdir()
        container_path = tmp_path / "container.sqsh"
        container_path.touch()

        slurm_env = {
            "SLURM_JOB_ID": "12345",
            "SLURM_JOBID": "12345",
            "SLURM_NODELIST": "gpu-[01-02]",
            "SLURM_JOB_NUM_NODES": "2",
            "SRTCTL_SOURCE_DIR": str(Path(__file__).parent.parent),
        }

        def mock_scontrol(cmd, **kwargs):
            if cmd[0] == "scontrol" and "hostnames" in cmd:
                result = MagicMock()
                result.stdout = "gpu-01\ngpu-02"
                result.returncode = 0
                return result
            raise subprocess.CalledProcessError(1, cmd)

        with patch.dict(os.environ, slurm_env):
            os.environ.pop("INFMAX_WORKSPACE", None)
            with (
                patch("subprocess.run", mock_scontrol),
                patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
            ):
                config = SrtConfig(
                    name="test",
                    model=ModelConfig(
                        path=str(model_path),
                        container=str(container_path),
                        precision="fp8",
                    ),
                    resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
                    roles={"prefill": RoleConfig(nodes=1), "decode": RoleConfig(nodes=1)},
                )
                runtime = RuntimeContext.from_config(config, job_id="12345", log_dir_base=tmp_path)

                assert Path("/infmax-workspace") not in runtime.container_mounts.values()


class TestExtraMountExpansion:
    """Test path expansion for recipe extra_mount entries."""

    def test_extra_mount_host_path_expands_environment_variables(self, tmp_path):
        import os
        import subprocess
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.core.runtime import RuntimeContext
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        model_path = tmp_path / "model"
        model_path.mkdir()
        container_path = tmp_path / "container.sqsh"
        container_path.touch()
        extra_root = tmp_path / "extra"
        extra_root.mkdir()

        slurm_env = {
            "SLURM_JOB_ID": "12345",
            "SLURM_JOBID": "12345",
            "SLURM_NODELIST": "gpu-[01-02]",
            "SLURM_JOB_NUM_NODES": "2",
            "SRTCTL_SOURCE_DIR": str(Path(__file__).parent.parent),
            "SRT_EXTRA_ROOT": str(extra_root),
        }

        def mock_scontrol(cmd, **kwargs):
            if cmd[0] == "scontrol" and "hostnames" in cmd:
                result = MagicMock()
                result.stdout = "gpu-01\ngpu-02"
                result.returncode = 0
                return result
            raise subprocess.CalledProcessError(1, cmd)

        with (
            patch.dict(os.environ, slurm_env),
            patch("subprocess.run", mock_scontrol),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            config = SrtConfig(
                name="test",
                model=ModelConfig(
                    path=str(model_path),
                    container=str(container_path),
                    precision="fp8",
                ),
                resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
                roles={"prefill": RoleConfig(nodes=1), "decode": RoleConfig(nodes=1)},
                extra_mount=("$SRT_EXTRA_ROOT:/extra",),
            )
            runtime = RuntimeContext.from_config(config, job_id="12345", log_dir_base=tmp_path)

            assert extra_root.resolve() in runtime.container_mounts
            assert runtime.container_mounts[extra_root.resolve()] == Path("/extra")


class TestDirectVllmMultiNode:
    """Multi-node aggregate support for the direct vllm frontend."""

    def _make_config(self, **resource_overrides):
        from srtctl.backends import VLLMBackend
        from srtctl.core.schema import FrontendConfig, ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        layout = {"agg_nodes": 2, "agg_workers": 1}
        facts = {"gpu_type": "b200", "gpus_per_node": 8}
        for key, value in resource_overrides.items():
            (layout if key.startswith(("prefill_", "decode_", "agg_")) else facts)[key] = value
        roles = {}
        for role in ("prefill", "decode", "agg"):
            spec = {k: layout[f"{role}_{k}"] for k in ("nodes", "workers") if layout.get(f"{role}_{k}") is not None}
            if spec:
                roles[role] = RoleConfig(**spec, **({"args": {"tensor-parallel-size": 8}} if role == "agg" else {}))
        return SrtConfig(
            name="t",
            model=ModelConfig(path="/m", container="/c.sqsh", precision="fp4"),
            resources=ResourceConfig(**facts),
            roles=roles,
            frontend=FrontendConfig(type="vllm", enable_multiple_frontends=False),
            engine=VLLMBackend(),
        )

    def _make_processes(self, nodes):
        from srtctl.core.topology import Process

        return [
            Process(
                node=node,
                gpu_indices=frozenset(range(8)),
                sys_port=8081,
                http_port=0,
                endpoint_mode="agg",
                endpoint_index=0,
                node_rank=rank,
            )
            for rank, node in enumerate(nodes)
        ]

    def _build_command(self, process, endpoint_processes):
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(roles={"agg": RoleConfig(args={"tensor-parallel-size": 8, "pipeline-parallel-size": 2})})
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.worker_model_arg = "/model"
        runtime.frontend_port = 9000
        runtime.network_interface = "eth0"

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            return backend.build_worker_command(
                process=process,
                endpoint_processes=endpoint_processes,
                runtime=runtime,
                frontend_type="vllm",
            )

    def test_schema_accepts_multi_node_aggregate(self):
        """agg_nodes > 1 no longer trips the vllm-frontend load-time validation."""
        cfg = self._make_config()
        assert cfg.topology.agg_nodes == 2
        assert cfg.frontend.type == "vllm"

    def test_schema_still_rejects_disaggregated(self):
        import pytest
        from marshmallow import ValidationError

        with pytest.raises(ValidationError, match="aggregate jobs only"):
            self._make_config(
                agg_nodes=None,
                agg_workers=None,
                prefill_nodes=1,
                decode_nodes=1,
                prefill_workers=1,
                decode_workers=1,
            )

    def test_schema_rejects_multiple_agg_workers(self):
        """Extra replicas have no router, so point the user at the dynamo frontend."""
        import pytest
        from marshmallow import ValidationError

        with pytest.raises(ValidationError, match="frontend.type: dynamo"):
            self._make_config(agg_workers=2)

    def test_multi_node_leader_owns_port_and_coordination(self):
        """Rank 0 keeps the OpenAI port and gets the torchrun-style flags."""
        leader, worker = self._make_processes(["node0", "node1"])

        cmd = self._build_command(leader, [leader, worker])

        assert cmd[:3] == ["vllm", "serve", "/model"]
        assert cmd[cmd.index("--host") + 1] == "0.0.0.0"
        assert cmd[cmd.index("--port") + 1] == "9000"
        assert cmd[cmd.index("--master-addr") + 1] == "10.0.0.1"
        assert cmd[cmd.index("--nnodes") + 1] == "2"
        assert cmd[cmd.index("--node-rank") + 1] == "0"
        assert "--headless" not in cmd
        assert "dynamo.vllm" not in cmd
        assert "--request-plane" not in cmd

    def test_multi_node_nonleader_runs_headless_without_port(self):
        """Ranks > 0 are headless engine workers and must not bind the API port."""
        leader, worker = self._make_processes(["node0", "node1"])

        cmd = self._build_command(worker, [leader, worker])

        assert cmd[:3] == ["vllm", "serve", "/model"]
        assert "--headless" in cmd
        assert cmd[cmd.index("--node-rank") + 1] == "1"
        assert cmd[cmd.index("--nnodes") + 1] == "2"
        assert cmd[cmd.index("--master-addr") + 1] == "10.0.0.1"
        assert "--host" not in cmd
        assert "--port" not in cmd

    def test_single_node_command_has_no_multinode_flags(self):
        """The original single-node command shape is unchanged."""
        (leader,) = self._make_processes(["node0"])

        cmd = self._build_command(leader, [leader])

        assert cmd[:3] == ["vllm", "serve", "/model"]
        assert cmd[cmd.index("--port") + 1] == "9000"
        assert "--nnodes" not in cmd
        assert "--node-rank" not in cmd
        assert "--master-addr" not in cmd
        assert "--headless" not in cmd

    def test_direct_vllm_strips_derived_flags_but_keeps_master_port(self):
        """Topology flags are ignored, while the rendezvous-port override reaches every rank."""
        leader, worker = self._make_processes(["node0", "node1"])
        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(
            roles={
                "agg": RoleConfig(
                    args={
                        "tensor-parallel-size": 8,
                        "pipeline-parallel-size": 2,
                        "headless": True,
                        "master-addr": "10.9.9.9",
                        "master-port": 26300,
                    }
                )
            }
        )
        from pathlib import Path
        from unittest.mock import MagicMock, call, patch

        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.frontend_port = 9000
        runtime.network_interface = "ib0"

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1") as mock_get_hostname_ip:
            leader_cmd = backend.build_worker_command(
                process=leader,
                endpoint_processes=[leader, worker],
                runtime=runtime,
                frontend_type="vllm",
            )
            worker_cmd = backend.build_worker_command(
                process=worker,
                endpoint_processes=[leader, worker],
                runtime=runtime,
                frontend_type="vllm",
            )

        assert leader_cmd.count("--headless") == 0
        assert worker_cmd.count("--headless") == 1
        assert leader_cmd[leader_cmd.index("--master-addr") + 1] == "10.0.0.1"
        assert "10.9.9.9" not in leader_cmd
        assert leader_cmd[leader_cmd.index("--master-port") + 1] == "26300"
        assert worker_cmd[worker_cmd.index("--master-port") + 1] == "26300"
        assert mock_get_hostname_ip.call_args_list == [call("node0", "ib0"), call("node0", "ib0")]

    def test_direct_vllm_logs_overridden_recipe_flags(self, caplog):
        """A flag that silently vanishes is undebuggable, so report recipe -> effective."""
        import logging
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend

        leader, worker = self._make_processes(["node0", "node1"])
        backend = VLLMBackend(
            roles={"agg": RoleConfig(args={"headless": True, "master-addr": "10.9.9.9", "nnodes": 8})}
        )
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.frontend_port = 9000
        runtime.network_interface = "ib0"

        with (
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
            caplog.at_level(logging.WARNING, logger="srtctl.backends.vllm"),
        ):
            backend.build_worker_command(
                process=leader,
                endpoint_processes=[leader, worker],
                runtime=runtime,
                frontend_type="vllm",
            )

        assert "--master-addr=10.9.9.9 -> 10.0.0.1" in caplog.text
        assert "--nnodes=8 -> 2" in caplog.text
        # The leader owns the API server, so the recipe's headless maps to nothing.
        assert "--headless=True -> not passed" in caplog.text

    def test_direct_vllm_override_report_is_quiet_without_recipe_flags(self, caplog):
        """No report when the recipe leaves the topology flags alone."""
        import logging

        leader, worker = self._make_processes(["node0", "node1"])

        with caplog.at_level(logging.WARNING, logger="srtctl.backends.vllm"):
            self._build_command(leader, [leader, worker])

        assert "Overriding topology-managed" not in caplog.text

    def test_dynamo_keeps_recipe_orchestration_flags_and_default_resolution(self):
        """Direct-vLLM topology ownership must not change existing Dynamo commands."""
        leader, worker = self._make_processes(["node0", "node1"])
        from pathlib import Path
        from unittest.mock import MagicMock, call, patch

        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(
            roles={
                "agg": RoleConfig(
                    args={
                        "tensor-parallel-size": 8,
                        "headless": True,
                        "host": "10.9.9.8",
                        "port": 9001,
                        "master-addr": "10.9.9.9",
                        "nnodes": 99,
                        "node-rank": 42,
                    }
                )
            }
        )
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.network_interface = "ib0"
        runtime.request_plane = "nats"

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1") as mock_get_hostname_ip:
            cmd = backend.build_worker_command(
                process=leader,
                endpoint_processes=[leader, worker],
                runtime=runtime,
                frontend_type="dynamo",
            )

        assert mock_get_hostname_ip.call_args_list == [call("node0")]
        assert cmd[cmd.index("--host") + 1] == "10.9.9.8"
        assert cmd[cmd.index("--port") + 1] == "9001"
        assert "10.9.9.9" in cmd
        assert "99" in cmd
        assert "42" in cmd
        assert "--headless" in cmd

    def test_no_dp_launch_mode_warning_for_direct_vllm(self, caplog):
        """dp_launch_mode does not apply here: vllm serve owns the local DP ranks."""
        import logging

        from srtctl.backends import VLLMBackend
        from srtctl.core.schema import FrontendConfig, ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        with caplog.at_level(logging.WARNING, logger="srtctl.core.schema"):
            SrtConfig(
                name="t",
                model=ModelConfig(path="/m", container="/c.sqsh", precision="fp4"),
                resources=ResourceConfig(gpu_type="b200", gpus_per_node=8),
                roles={"agg": RoleConfig(nodes=2, workers=1, args={"data-parallel-size": 16})},
                frontend=FrontendConfig(type="vllm", enable_multiple_frontends=False),
                engine=VLLMBackend(),
            )

        assert "dp_launch_mode" not in caplog.text

    def test_deprecated_per_gpu_warning_fires_for_dynamo(self, caplog):
        """Explicit per-GPU compatibility mode warns Dynamo users to migrate."""
        import logging

        from srtctl.backends import VLLMBackend
        from srtctl.core.schema import FrontendConfig, ModelConfig, ResourceConfig, RoleConfig, SrtConfig

        with caplog.at_level(logging.WARNING, logger="srtctl.core.schema"):
            SrtConfig(
                name="t",
                model=ModelConfig(path="/m", container="/c.sqsh", precision="fp4"),
                resources=ResourceConfig(gpu_type="b200", gpus_per_node=8),
                roles={"agg": RoleConfig(nodes=2, workers=1, args={"data-parallel-size": 16})},
                frontend=FrontendConfig(type="dynamo"),
                engine=VLLMBackend(dp_launch_mode="per_gpu"),
            )

        assert "deprecated dp_launch_mode=per_gpu" in caplog.text

    def test_direct_vllm_keeps_api_server_count_on_leader_only(self):
        """vLLM rejects --api-server-count alongside --headless, so only rank 0 keeps it.

        The flag matters under DP: without it vLLM defaults to one API server per
        DP rank and then disables throughput/KV-cache stat logging.
        """
        leader, worker = self._make_processes(["node0", "node1"])
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(
            roles={
                "agg": RoleConfig(
                    args={
                        "data-parallel-size": 16,
                        "tensor-parallel-size": 1,
                        "api-server-count": 1,
                    }
                )
            }
        )
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.frontend_port = 9000

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            leader_cmd = backend.build_worker_command(
                process=leader,
                endpoint_processes=[leader, worker],
                runtime=runtime,
                frontend_type="vllm",
            )
            worker_cmd = backend.build_worker_command(
                process=worker,
                endpoint_processes=[leader, worker],
                runtime=runtime,
                frontend_type="vllm",
            )

        assert leader_cmd[leader_cmd.index("--api-server-count") + 1] == "1"
        assert "--api-server-count" not in worker_cmd
        assert worker_cmd[worker_cmd.index("--data-parallel-size") + 1] == "16"

    def test_direct_vllm_single_node_keeps_api_server_count(self):
        """Single-node jobs have no headless rank, so the recipe value is untouched."""
        (leader,) = self._make_processes(["node0"])
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends import VLLMBackend

        backend = VLLMBackend(roles={"agg": RoleConfig(args={"api-server-count": 1})})
        runtime = MagicMock()
        runtime.model_path = Path("/model")
        runtime.is_hf_model = False
        runtime.frontend_port = 9000

        with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
            cmd = backend.build_worker_command(
                process=leader,
                endpoint_processes=[leader],
                runtime=runtime,
                frontend_type="vllm",
            )

        assert cmd[cmd.index("--api-server-count") + 1] == "1"


class TestSequentialNodeStart:
    """Tests for TRTLLMBackend.sequential_node_start feature."""

    def test_sequential_node_start_defaults_to_false(self):
        from srtctl.backends.trtllm import TRTLLMBackend

        backend = TRTLLMBackend()
        assert not backend.sequential_node_start

    def test_sequential_node_start_can_be_enabled(self):
        from srtctl.backends.trtllm import TRTLLMBackend

        backend = TRTLLMBackend(sequential_node_start=True)
        assert backend.sequential_node_start

    def test_sequential_node_start_batch_size(self):
        from srtctl.backends.trtllm import TRTLLMBackend

        backend = TRTLLMBackend(sequential_node_start=2)
        assert backend.sequential_node_start == 2

    def test_start_all_workers_sequential_same_node(self, tmp_path):
        """Workers on the same node are started one-by-one when sequential_node_start=True."""
        import os
        import subprocess
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends.trtllm import TRTLLMBackend
        from srtctl.cli.mixins.worker_stage import WorkerStageMixin
        from srtctl.core.processes import ManagedProcess
        from srtctl.core.runtime import RuntimeContext
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig
        from srtctl.core.topology import Process

        model_path = tmp_path / "model"
        model_path.mkdir()
        container_path = tmp_path / "container.sqsh"
        container_path.touch()

        slurm_env = {
            "SLURM_JOB_ID": "12345",
            "SLURM_JOBID": "12345",
            "SLURM_NODELIST": "gpu-01",
            "SLURM_JOB_NUM_NODES": "1",
            "SRTCTL_SOURCE_DIR": str(Path(__file__).parent.parent),
        }

        def mock_scontrol(cmd, **kwargs):
            if cmd[0] == "scontrol" and "hostnames" in cmd:
                result = MagicMock()
                result.stdout = "gpu-01"
                result.returncode = 0
                return result
            raise subprocess.CalledProcessError(1, cmd)

        with (
            patch.dict(os.environ, slurm_env),
            patch("subprocess.run", mock_scontrol),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            config = SrtConfig(
                name="test",
                model=ModelConfig(
                    path=str(model_path),
                    container=str(container_path),
                    precision="fp8",
                ),
                resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
                roles={"decode": RoleConfig(nodes=1, workers=2)},
                engine=TRTLLMBackend(sequential_node_start=True),
            )
            runtime = RuntimeContext.from_config(config, job_id="12345", log_dir_base=tmp_path)

            # Two decode workers on the same node (gpu-01), each using 4 GPUs
            proc_a = Process(
                node="gpu-01",
                gpu_indices=frozenset([0, 1, 2, 3]),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="decode",
                endpoint_index=0,
                node_rank=0,
            )
            proc_b = Process(
                node="gpu-01",
                gpu_indices=frozenset([4, 5, 6, 7]),
                sys_port=8082,
                http_port=30001,
                endpoint_mode="decode",
                endpoint_index=1,
                node_rank=0,
            )

            class MockWorkerStage(WorkerStageMixin):
                def __init__(self, cfg, rt):
                    self.config = cfg
                    self.runtime = rt

                @property
                def backend_processes(self):
                    return [proc_a, proc_b]

            worker_stage = MockWorkerStage(config, runtime)

            call_order = []

            def fake_start_endpoint(ep_procs):
                leader = ep_procs[0]
                call_order.append(("start", leader.endpoint_index))
                mp = MagicMock(spec=ManagedProcess)
                mp.name = f"decode_{leader.endpoint_index}_gpu-01"
                return mp

            def fake_wait_ready(leader):
                call_order.append(("wait", leader.endpoint_index))

            with (
                patch.object(worker_stage, "start_endpoint_worker", side_effect=fake_start_endpoint),
                patch.object(worker_stage, "_wait_for_worker_ready", side_effect=fake_wait_ready),
            ):
                worker_stage.start_all_workers()

            # start(0) → wait(0) → start(1)  (no wait after last)
            assert ("start", 0) in call_order
            assert ("start", 1) in call_order
            assert ("wait", 0) in call_order
            # wait must happen between the two starts
            assert call_order.index(("wait", 0)) > call_order.index(("start", 0))
            assert call_order.index(("start", 1)) > call_order.index(("wait", 0))
            # no wait after the last worker
            assert ("wait", 1) not in call_order

    def test_start_all_workers_no_wait_when_disabled(self, tmp_path):
        """Workers are all started without intermediate waits when sequential_node_start=False."""
        import os
        import subprocess
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends.trtllm import TRTLLMBackend
        from srtctl.cli.mixins.worker_stage import WorkerStageMixin
        from srtctl.core.processes import ManagedProcess
        from srtctl.core.runtime import RuntimeContext
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig
        from srtctl.core.topology import Process

        model_path = tmp_path / "model"
        model_path.mkdir()
        container_path = tmp_path / "container.sqsh"
        container_path.touch()

        slurm_env = {
            "SLURM_JOB_ID": "12345",
            "SLURM_JOBID": "12345",
            "SLURM_NODELIST": "gpu-01",
            "SLURM_JOB_NUM_NODES": "1",
            "SRTCTL_SOURCE_DIR": str(Path(__file__).parent.parent),
        }

        def mock_scontrol(cmd, **kwargs):
            if cmd[0] == "scontrol" and "hostnames" in cmd:
                result = MagicMock()
                result.stdout = "gpu-01"
                result.returncode = 0
                return result
            raise subprocess.CalledProcessError(1, cmd)

        with (
            patch.dict(os.environ, slurm_env),
            patch("subprocess.run", mock_scontrol),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            config = SrtConfig(
                name="test",
                model=ModelConfig(
                    path=str(model_path),
                    container=str(container_path),
                    precision="fp8",
                ),
                resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
                roles={"decode": RoleConfig(nodes=1, workers=2)},
                engine=TRTLLMBackend(sequential_node_start=False),
            )
            runtime = RuntimeContext.from_config(config, job_id="12345", log_dir_base=tmp_path)

            proc_a = Process(
                node="gpu-01",
                gpu_indices=frozenset([0, 1, 2, 3]),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="decode",
                endpoint_index=0,
                node_rank=0,
            )
            proc_b = Process(
                node="gpu-01",
                gpu_indices=frozenset([4, 5, 6, 7]),
                sys_port=8082,
                http_port=30001,
                endpoint_mode="decode",
                endpoint_index=1,
                node_rank=0,
            )

            class MockWorkerStage(WorkerStageMixin):
                def __init__(self, cfg, rt):
                    self.config = cfg
                    self.runtime = rt

                @property
                def backend_processes(self):
                    return [proc_a, proc_b]

            worker_stage = MockWorkerStage(config, runtime)

            wait_called = []

            def fake_start_endpoint(ep_procs):
                mp = MagicMock(spec=ManagedProcess)
                mp.name = f"decode_{ep_procs[0].endpoint_index}_gpu-01"
                return mp

            def fake_wait_ready(leader):
                wait_called.append(leader.endpoint_index)

            with (
                patch.object(worker_stage, "start_endpoint_worker", side_effect=fake_start_endpoint),
                patch.object(worker_stage, "_wait_for_worker_ready", side_effect=fake_wait_ready),
            ):
                worker_stage.start_all_workers()

            # No readiness waits should have been called
            assert wait_called == []

    def test_sequential_node_start_no_wait_when_only_one_worker_per_node(self, tmp_path):
        """When sequential_node_start=True but each node has only one worker, no wait occurs."""
        import os
        import subprocess
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from srtctl.backends.trtllm import TRTLLMBackend
        from srtctl.cli.mixins.worker_stage import WorkerStageMixin
        from srtctl.core.processes import ManagedProcess
        from srtctl.core.runtime import RuntimeContext
        from srtctl.core.schema import ModelConfig, ResourceConfig, RoleConfig, SrtConfig
        from srtctl.core.topology import Process

        model_path = tmp_path / "model"
        model_path.mkdir()
        container_path = tmp_path / "container.sqsh"
        container_path.touch()

        slurm_env = {
            "SLURM_JOB_ID": "12345",
            "SLURM_JOBID": "12345",
            "SLURM_NODELIST": "gpu-[01-02]",
            "SLURM_JOB_NUM_NODES": "2",
            "SRTCTL_SOURCE_DIR": str(Path(__file__).parent.parent),
        }

        def mock_scontrol(cmd, **kwargs):
            if cmd[0] == "scontrol" and "hostnames" in cmd:
                result = MagicMock()
                result.stdout = "gpu-01\ngpu-02"
                result.returncode = 0
                return result
            raise subprocess.CalledProcessError(1, cmd)

        with (
            patch.dict(os.environ, slurm_env),
            patch("subprocess.run", mock_scontrol),
            patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        ):
            config = SrtConfig(
                name="test",
                model=ModelConfig(
                    path=str(model_path),
                    container=str(container_path),
                    precision="fp8",
                ),
                resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
                roles={"decode": RoleConfig(nodes=2, workers=2)},
                engine=TRTLLMBackend(sequential_node_start=True),
            )
            runtime = RuntimeContext.from_config(config, job_id="12345", log_dir_base=tmp_path)

            # One decode worker per node — different leader nodes
            proc_a = Process(
                node="gpu-01",
                gpu_indices=frozenset(range(8)),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="decode",
                endpoint_index=0,
                node_rank=0,
            )
            proc_b = Process(
                node="gpu-02",
                gpu_indices=frozenset(range(8)),
                sys_port=8082,
                http_port=30001,
                endpoint_mode="decode",
                endpoint_index=1,
                node_rank=0,
            )

            class MockWorkerStage(WorkerStageMixin):
                def __init__(self, cfg, rt):
                    self.config = cfg
                    self.runtime = rt

                @property
                def backend_processes(self):
                    return [proc_a, proc_b]

            worker_stage = MockWorkerStage(config, runtime)

            wait_called = []

            def fake_start_endpoint(ep_procs):
                mp = MagicMock(spec=ManagedProcess)
                mp.name = f"decode_{ep_procs[0].endpoint_index}_{ep_procs[0].node}"
                return mp

            with (
                patch.object(worker_stage, "start_endpoint_worker", side_effect=fake_start_endpoint),
                patch.object(worker_stage, "_wait_for_worker_ready", side_effect=lambda p: wait_called.append(p)),
            ):
                worker_stage.start_all_workers()

            # Each node has only 1 worker — no wait should be triggered
            assert wait_called == []


class TestClusterGpuDefaults:
    """resources.gpu_type / gpus_per_node inherit from srtslurm.yaml when omitted."""

    def _recipe(self, resources: dict, roles: dict) -> dict:
        return {
            "schema": 2,
            "name": "gpu-defaults",
            "model": {"path": "/m", "container": "/c.sqsh", "precision": "fp8"},
            "resources": resources,
            "roles": roles,
        }

    def test_recipe_without_gpu_type_inherits_default_gpu_type(self):
        from srtctl.core.config import resolve_config_with_defaults

        resolved = resolve_config_with_defaults(
            self._recipe({}, {"agg": {"nodes": 1, "workers": 1}}),
            {"default_gpu_type": "gb200", "gpus_per_node": 4},
        )
        assert resolved["resources"]["gpu_type"] == "gb200"
        assert resolved["resources"]["gpus_per_node"] == 4

    def test_recipe_gpu_fields_win_over_cluster_defaults(self):
        from srtctl.core.config import resolve_config_with_defaults

        resolved = resolve_config_with_defaults(
            self._recipe({"gpu_type": "h100", "gpus_per_node": 8}, {"agg": {"nodes": 1}}),
            {"default_gpu_type": "gb200", "gpus_per_node": 4},
        )
        assert resolved["resources"]["gpu_type"] == "h100"
        assert resolved["resources"]["gpus_per_node"] == 8

    def test_recipe_without_gpu_type_and_no_cluster_default_loads(self):
        from srtctl.core.config import resolve_config_with_defaults
        from srtctl.core.schema import SrtConfig

        resolved = resolve_config_with_defaults(self._recipe({}, {"agg": {"nodes": 1, "workers": 1}}), None)
        config = SrtConfig.Schema().load(resolved)
        assert config.resources.gpu_type is None
        assert config.resources.gpus_per_node == 4


class TestBenchmarkTypeValidation:
    """benchmark.type must name a registered runner (or 'manual')."""

    def _recipe(self, benchmark: dict) -> dict:
        return {
            "name": "bench-type",
            "model": {"path": "/m", "container": "/c.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1, "workers": 1}},
            "benchmark": benchmark,
        }

    def test_registered_and_manual_types_load(self):
        from srtctl.core.schema import SrtConfig

        for btype in ("manual", "sa-bench", "custom", "mmlu", "trace-replay", "mooncake-router"):
            benchmark = {"type": btype}
            if btype == "custom":
                benchmark["command"] = "echo hi"
            config = SrtConfig.Schema().load(self._recipe(benchmark))
            assert config.benchmark.type == btype

    def test_unknown_type_is_rejected_at_load(self):
        import pytest

        from srtctl.core.schema import SrtConfig

        with pytest.raises(Exception, match="gsm8k-bench"):
            SrtConfig.Schema().load(self._recipe({"type": "gsm8k-bench"}))

    def test_benchmark_type_enum_is_gone(self):
        import srtctl.core.schema as schema_mod

        assert not hasattr(schema_mod, "BenchmarkType")


class TestClusterConfigPreflight:
    """`preflight: false` in srtslurm.yaml must be a declared key (an unknown key
    rejects the whole file) and must switch the pre-submit check off in apply."""

    def test_cluster_schema_accepts_the_key_and_defaults_on(self):
        from srtctl.core.schema import ClusterConfig

        assert ClusterConfig.Schema().load({}).preflight is True
        assert ClusterConfig.Schema().load({"preflight": False}).preflight is False

    def test_apply_skips_preflight_when_cluster_file_says_so(self, tmp_path, monkeypatch):
        from unittest.mock import patch

        import yaml

        from srtctl.cli import submit as submit_cli

        monkeypatch.delenv("SRTSLURM_CONFIG", raising=False)

        cfg = tmp_path / "cfg.yaml"
        cfg.write_text(
            yaml.safe_dump(
                {
                    "schema": 2,
                    "name": "cluster-preflight-off",
                    "model": {"path": "/raid/only-on-compute", "container": "/c.sqsh", "precision": "fp8"},
                    "resources": {"gpu_type": "h100", "gpus_per_node": 8},
                    "frontend": {"type": "sglang", "enable_multiple_frontends": False},
                    "engine": "sglang",
                    "roles": {"agg": {"nodes": 1, "workers": 1, "gpus": 8}},
                    "benchmark": {"type": "manual"},
                }
            )
        )

        def setting(key, default=None):
            return False if key == "preflight" else default

        seen = {}

        def fake_submit(config_path, **kwargs):
            seen.update(kwargs)

        monkeypatch.setattr(sys, "argv", ["srtctl", "apply", "-f", str(cfg), "-y"])
        with (
            patch("srtctl.cli.submit.get_srtslurm_setting", side_effect=setting),
            patch("srtctl.cli.submit.submit_single", side_effect=fake_submit),
        ):
            submit_cli.main()
        assert seen["enforce_preflight"] is False


class TestHealthCheckFatalLogMarkers:
    """health_check owns the switch and the extra patterns for the worker log watch."""

    def test_defaults_watch_with_the_backend_table_only(self):
        from srtctl.core.schema import HealthCheckConfig

        health_check = HealthCheckConfig()
        assert health_check.fatal_log_markers is True
        assert health_check.extra_fatal_log_patterns == []

    def test_recipe_can_switch_off_and_add_patterns(self):
        from srtctl.core.schema import HealthCheckConfig

        health_check = HealthCheckConfig.Schema().load(
            {
                "max_attempts": 30,
                "interval_seconds": 10,
                "fatal_log_markers": False,
                "extra_fatal_log_patterns": ["CUDA error: out of memory", r"^Rank\\d+ Task exit code: 137$"],
            }
        )
        assert health_check.fatal_log_markers is False
        assert health_check.extra_fatal_log_patterns == ["CUDA error: out of memory", r"^Rank\\d+ Task exit code: 137$"]

    def test_extra_patterns_must_be_regular_expressions(self):
        from marshmallow import ValidationError

        from srtctl.core.schema import HealthCheckConfig

        with pytest.raises(ValidationError, match="regular expression"):
            HealthCheckConfig.Schema().load({"extra_fatal_log_patterns": ["("]})
