# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-node llama.cpp serving with a local GGUF model."""

from __future__ import annotations

import builtins
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from marshmallow import Schema, ValidationError
from marshmallow_dataclass import dataclass

from srtctl.backends.base import Backend, BoundRolesField, RoleSettings, WorkerMode
from srtctl.backends.sglang import _config_to_cli_args
from srtctl.ports import DYN_SYSTEM_PORT_BASE

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import ProfilingConfig
    from srtctl.core.topology import Endpoint, NodePortAllocator, Process


# Value-taking booleans, JSON-valued options and reserved option/env pairs in llama.cpp b12464,
# common/arg.cpp at d3c3e242c16b8cbf51400fad410cd69b22d64f35.
_ON_OFF_FLAGS = frozenset({"flash-attn", "fit", "lazy-mode", "reasoning", "log-colors"})
_JSON_OPTIONS = frozenset({"chat-template-kwargs", "json-schema", "mcp-servers-json", "ui-config", "webui-config"})
_RESERVED_OPTIONS = {
    "model": "LLAMA_ARG_MODEL",
    "host": "LLAMA_ARG_HOST",
    "port": "LLAMA_ARG_PORT",
    "hf-repo": "LLAMA_ARG_HF_REPO",
    "hf-file": "LLAMA_ARG_HF_FILE",
    "docker-repo": "LLAMA_ARG_DOCKER_REPO",
    "model-url": "LLAMA_ARG_MODEL_URL",
    "api-key": "LLAMA_API_KEY",
    "api-key-file": "LLAMA_ARG_API_KEY_FILE",
    "api-prefix": "LLAMA_ARG_API_PREFIX",
    "ssl-key-file": "LLAMA_ARG_SSL_KEY_FILE",
    "ssl-cert-file": "LLAMA_ARG_SSL_CERT_FILE",
}
# roles.agg.args.metrics is the one switch for the metrics endpoint, so its env spelling is reserved too.
_RESERVED_ENV = frozenset({*_RESERVED_OPTIONS.values(), "LLAMA_ARG_ENDPOINT_METRICS"})
# Where the official server images install llama-server without adding it to PATH (.devops/*.Dockerfile).
_IMAGE_BINARY_DIR = "/app"
# Shard names are "%s-%05d-of-%05d.gguf" (src/llama.cpp), and src/llama-model-loader.cpp
# refuses to load a split model from any shard but the first.
_GGUF_SHARD = re.compile(r"-(\d{5,})-of-(\d{5,})(\.gguf)$", re.IGNORECASE)


def _split_aliases(value: Any) -> list[str]:
    """Comma-separated ``--alias`` names as llama-server reads them: stripped, empty entries dropped."""
    return [name for part in str(value).split(",") if (name := part.strip())]


@dataclass(frozen=True)
class LlamaCppBackend(Backend):
    """Run one ``llama-server`` against a GGUF file inside ``model.path``.

    ``roles.agg.args`` carries llama.cpp CLI options (for example ``ctx-size``,
    ``n-gpu-layers`` and ``parallel``); ``alias`` also sets the model name used
    by benchmark clients, and ``metrics: false`` turns off the ``/metrics``
    endpoint that is otherwise served.
    """

    # GGUF filename relative to the model.path directory (may include subdirectories).
    model_file: str
    # Engine type discriminator.
    type: Literal["llamacpp"] = "llamacpp"
    # Server executable for a custom build; unset runs `llama-server` from PATH, then from the official images' `/app`.
    binary: str | None = None
    # Per-role arguments and environment, bound from the recipe's roles block at load time.
    roles: Mapping[str, RoleSettings] = field(default_factory=dict, metadata={"marshmallow_field": BoundRolesField()})

    required_frontend: ClassVar[str | None] = "llamacpp"
    Schema: ClassVar[builtins.type[Schema]] = Schema

    def __post_init__(self) -> None:
        path = PurePosixPath(self.model_file)
        if not self.model_file.strip() or path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".gguf":
            raise ValidationError("engine.model_file must be a relative .gguf filename inside model.path")
        shard = _GGUF_SHARD.search(self.model_file)
        if shard and int(shard[1]) != 1:
            first = f"{self.model_file[: shard.start()]}-{1:0{len(shard[1])}d}-of-{shard[2]}{shard[3]}"
            raise ValidationError(
                f"engine.model_file names shard {int(shard[1])} of {int(shard[2])}; use the first shard, {first!r}: "
                "llama-server loads the others from the same directory"
            )
        if self.binary is not None and not self.binary.strip():
            raise ValidationError("engine.binary must not be empty; omit it to run llama-server from PATH or /app")
        for role, settings in self.roles.items():
            managed = {key.replace("_", "-") for key in settings.args} & _RESERVED_OPTIONS.keys()
            if managed:
                raise ValidationError(
                    f"roles.{role}.args contains SRT-managed flags: {', '.join(sorted(managed))}; "
                    "use engine.model_file, and let SRT select the host and port; "
                    "model downloads, API authentication, API prefixes and TLS are unsupported"
                )
            for key, value in settings.args.items():
                self._validate_argument(f"roles.{role}.args.{key}", key.replace("_", "-"), value)
            self.validate_environment(settings.env, f"roles.{role}.env")

    @staticmethod
    def _validate_argument(location: str, option: str, value: Any) -> None:
        """Reject YAML values that have no unambiguous llama-server spelling."""
        if option == "alias" and value is not None and not _split_aliases(value):
            raise ValidationError(f"{location} has no model name; omit it to serve the GGUF filename")
        if option == "metrics":
            if value is not None and not isinstance(value, bool):
                raise ValidationError(f"{location} must be true or false")
            return
        if value is False and option not in _ON_OFF_FLAGS:
            opposite = option.removeprefix("no-") if option.startswith("no-") else f"no-{option}"
            raise ValidationError(
                f"{location}: false would not reach llama-server; omit the key to keep the server's default, "
                f"or set the opposite flag if llama-server has one, e.g. {opposite}: true"
            )
        if isinstance(value, dict) and option not in _JSON_OPTIONS:
            raise ValidationError(
                f"{location} does not accept a YAML mapping; only {', '.join(sorted(_JSON_OPTIONS))} take JSON"
            )
        if isinstance(value, list):
            if option != "control-vector-layer-range":
                raise ValidationError(
                    f"{location} does not accept a YAML list; "
                    'use a quoted string for comma-separated values, e.g. tensor-split: "0.5,0.5"'
                )
            if len(value) != 2:
                raise ValidationError(f"{location} requires two values: [START, END]")

    @staticmethod
    def validate_environment(environment: Mapping[str, str], location: str) -> None:
        """Keep explicit recipe environment overrides consistent with the managed server contract."""
        reserved = environment.keys() & _RESERVED_ENV
        if reserved:
            raise ValidationError(
                f"{location} contains SRT-managed llama.cpp environment variables: {', '.join(sorted(reserved))}; "
                "use engine.model_file and roles.agg.args.metrics with the local GGUF and unauthenticated HTTP endpoint"
            )

    def _model_aliases(self) -> list[str]:
        alias = self.get_config_for_mode("agg").get("alias")
        return [PurePosixPath(self.model_file).stem] if alias is None else _split_aliases(alias)

    def get_served_model_name(self, default: str) -> str:
        return self._model_aliases()[0]

    def required_model_files(self) -> dict[str, str]:
        return {"model_file": self.model_file}

    def metrics_enabled(self, mode: WorkerMode = "agg") -> bool:
        """Whether the server gets ``--metrics``: on unless ``roles.<role>.args`` sets ``metrics: false``."""
        return self.get_config_for_mode(mode).get("metrics") is not False

    def get_metrics_path(self, mode: WorkerMode) -> str | None:
        return super().get_metrics_path(mode) if self.metrics_enabled(mode) else None

    def get_worker_preamble(self, mode: WorkerMode) -> str | None:
        # Appended, so a llama-server already on PATH wins over the image's.
        return f'export PATH="$PATH:{_IMAGE_BINARY_DIR}"' if self.binary is None else None

    def launch_settings(self) -> dict[str, str]:
        return {
            "model_file": self.model_file,
            "binary": self.binary or f"llama-server (from PATH, then {_IMAGE_BINARY_DIR})",
        }

    def allocate_endpoints(
        self,
        num_prefill: int,
        num_decode: int,
        num_agg: int,
        gpus_per_prefill: int,
        gpus_per_decode: int,
        gpus_per_agg: int,
        gpus_per_node: int,
        available_nodes: Sequence[str],
        spread_workers: bool = False,
        gpu_indices_by_mode: Mapping[WorkerMode, Sequence[frozenset[int]]] | None = None,
        colocated_decode: bool = False,
    ) -> list[Endpoint]:
        from srtctl.core.topology import allocate_endpoints

        if num_prefill or num_decode or num_agg != 1 or gpus_per_agg > gpus_per_node:
            raise ValueError("llamacpp requires exactly one aggregate worker on one node")
        return allocate_endpoints(
            num_prefill=num_prefill,
            num_decode=num_decode,
            num_agg=num_agg,
            gpus_per_prefill=gpus_per_prefill,
            gpus_per_decode=gpus_per_decode,
            gpus_per_agg=gpus_per_agg,
            gpus_per_node=gpus_per_node,
            available_nodes=available_nodes,
            spread_workers=spread_workers,
            gpu_indices_by_mode=gpu_indices_by_mode,
            colocated_decode=colocated_decode,
        )

    def endpoints_to_processes(
        self,
        endpoints: list[Endpoint],
        base_sys_port: int = DYN_SYSTEM_PORT_BASE,
        port_allocator: NodePortAllocator | None = None,
        frontend_type: str = "dynamo",
        dynamo_sidecar: bool = False,
    ) -> list[Process]:
        from srtctl.core.topology import endpoints_to_processes

        if dynamo_sidecar or any(endpoint.mode != "agg" or len(endpoint.nodes) != 1 for endpoint in endpoints):
            raise ValueError("llamacpp supports single-node aggregate workers without Dynamo sidecars")
        return endpoints_to_processes(
            endpoints, base_sys_port=base_sys_port, port_allocator=port_allocator, bootstrap_ports=False
        )

    def build_worker_command(
        self,
        process: Process,
        endpoint_processes: list[Process],
        runtime: RuntimeContext,
        frontend_type: str = "dynamo",
        nsys_prefix: list[str] | None = None,
        dump_config_path: Path | None = None,
        profiling: ProfilingConfig | None = None,
    ) -> list[str]:
        from srtctl.frontends import get_frontend

        frontend = get_frontend(frontend_type)
        if frontend.type != self.required_frontend:
            raise ValueError(f"llamacpp requires frontend.type: {self.required_frontend}")
        if process.endpoint_mode != "agg" or not process.is_leader or len(endpoint_processes) != 1:
            raise ValueError("llamacpp requires one aggregate server process on one node")
        config = self.get_config_for_mode(process.endpoint_mode)
        config["alias"] = ",".join(self._model_aliases())
        config["metrics"] = self.metrics_enabled(process.endpoint_mode)
        for key, value in config.items():
            if isinstance(value, bool) and key.replace("_", "-") in _ON_OFF_FLAGS:
                config[key] = "on" if value else "off"
            elif isinstance(value, dict):
                config[key] = json.dumps(value, separators=(",", ":"))
        port = (
            runtime.frontend_port if frontend.worker_api_port(process.endpoint_mode) == "public" else process.http_port
        )
        return [
            *(nsys_prefix or []),
            self.binary or "llama-server",
            "--model",
            str(PurePosixPath(runtime.worker_model_arg) / self.model_file),
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            *_config_to_cli_args(config),
        ]
