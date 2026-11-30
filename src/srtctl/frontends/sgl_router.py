# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang's Rust router (`frontend.type: sgl-router`).

``sgl-router`` (https://github.com/sgl-project/sglang/tree/main/sgl-router) is the
KV-aware router that ships in the SGLang repository. It replaces the Model Gateway
that ``frontend.type: sglang-router`` launches, and it rejects that gateway's
flags (``--pd-disaggregation``, ``--prefill``, ``--decode``). It takes one flat
``--worker-urls`` list: each engine discloses its prefill/decode role and
bootstrap port in ``/server_info`` (``src/discovery/static_urls.rs``), so the
workers are the same direct ``sglang.launch_server`` processes as for the other
static routers.
"""

import re
from typing import TYPE_CHECKING, Any, ClassVar

import requests

from srtctl.core.health import WorkerHealthResult
from srtctl.frontends.base import register_frontend
from srtctl.frontends.static_router import RouterWorker, StaticRouterFrontend, setup_script_preamble

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.topology import Process

# sgl-router's WorkerMode (``src/discovery/types.rs``) to the static-router stats key.
_MODE_STATS = {"prefill": "prefill_count", "decode": "decode_count", "plain": "regular_count"}
_WORKERS_METRIC_RE = re.compile(r'^sgl_router_workers\{[^}]*mode="(prefill|decode|plain)"[^}]*\}\s+([0-9.eE+-]+)\s*$')
_WORKER_HEALTH_RE = re.compile(r"^sgl_router_worker_health\{[^}]*\}\s+([0-9.eE+-]+)\s*$")


@register_frontend("sgl-router")
class SGLRouterFrontend(StaticRouterFrontend):
    """SGLang's Rust router in front of direct SGLang HTTP workers."""

    type: ClassVar[str] = "sgl-router"
    required_backend: ClassVar[str | None] = "sglang"
    executable: ClassVar[tuple[str, ...]] = ("sgl-router",)
    # Unused: roles are self-disclosed, and the router rejects the gateway's P/D flags.
    pd_flag: ClassVar[str] = ""
    process_name: ClassVar[str] = "sgl_router"
    log_label: ClassVar[str | None] = "router"
    # The router introspects a static worker three times, 100 ms apart, and then registers it as a
    # plain worker serving no model (``src/workers/introspect.rs``), so every engine is up first.
    wait_for_workers_before_start: ClassVar[bool] = True

    def validate(self, config: Any) -> None:
        """The router reaches engines over HTTP only."""
        for mode in config.roles:
            if config.backend_for_role(mode).is_grpc_mode(mode):
                raise ValueError(f"frontend.type: sgl-router needs HTTP workers; remove grpc-mode from roles.{mode}")

    def build_router_command(self, workers: list[RouterWorker], host: str, port: int, backend: Any) -> list[str]:
        """One flat URL list for aggregate and prefill/decode topologies alike."""
        if not workers:
            raise ValueError("Static router topology has no routable workers")
        return [
            *self.executable,
            "--worker-urls",
            *(worker.url for worker in workers),
            "--host",
            host,
            "--port",
            str(port),
        ]

    def get_managed_frontend_args(
        self,
        config: Any,
        backend: Any,
        backend_processes: "list[Process]",
        runtime: "RuntimeContext | None" = None,
    ) -> list[str]:
        """``--model-id`` (required; must be the engines' served name) and a tokenizer the router can read offline.

        ``--tokenizer-path`` takes a ``tokenizer.json`` file or a HuggingFace repo id;
        without it the router downloads the tokenizer for ``--model-id``.
        """
        active = {
            str(key).replace("_", "-")
            for key, value in (config.frontend.args or {}).items()
            if value is not None and value is not False
        }
        managed: list[str] = []
        if "model-id" not in active:
            served = (
                backend.get_served_model_name(runtime.model_path.name)
                if runtime is not None and backend is not None
                else config.served_model_name
            )
            managed.extend(["--model-id", served])
        if not active.intersection({"tokenizer-path", "no-tokenizer"}) and runtime is not None:
            model = runtime.shared_model_arg
            managed.extend(["--tokenizer-path", model if runtime.is_hf_model else f"{model}/tokenizer.json"])
        return managed

    def parse_health(self, response_json: Any, expected_prefill: int, expected_decode: int) -> WorkerHealthResult:
        """``GET /workers`` lists ``WorkerView`` records; count the registered, healthy ones that resolved a model."""
        stats = dict.fromkeys(_MODE_STATS.values(), 0)
        for worker in response_json if isinstance(response_json, list) else []:
            state = worker.get("runtime") or {}
            if state.get("registered") and state.get("healthy") and state.get("resolved_model_ids"):
                stats[_MODE_STATS[state.get("mode", "plain")]] += 1
        return super().parse_health({"stats": stats}, expected_prefill, expected_decode)

    def parse_metrics_health(
        self, metrics_text: str, expected_prefill: int, expected_decode: int
    ) -> WorkerHealthResult:
        """Fallback readiness parser for ``sgl-router`` builds whose ``/workers`` route is not mounted."""
        stats = dict.fromkeys(_MODE_STATS.values(), 0)
        health_values: list[float] = []
        for line in metrics_text.splitlines():
            if m := _WORKERS_METRIC_RE.match(line):
                stats[_MODE_STATS[m.group(1)]] += int(float(m.group(2)))
            elif m := _WORKER_HEALTH_RE.match(line):
                health_values.append(float(m.group(1)))
        if not health_values or any(val < 1.0 for val in health_values):
            healthy = sum(1 for val in health_values if val >= 1.0)
            return WorkerHealthResult(
                ready=False,
                message=f"sgl-router /metrics reports {healthy}/{len(health_values)} healthy workers",
                prefill_expected=expected_prefill,
                decode_expected=expected_decode,
            )
        return super().parse_health({"stats": stats}, expected_prefill, expected_decode)

    def probe_ready(
        self, host: str, port: int, expected_prefill: int, expected_decode: int, config: Any
    ) -> WorkerHealthResult:
        """Probe ``GET /workers`` and fall back to ``/readyz``, ``/v1/models``, and ``/metrics`` on 404."""
        base = f"http://{host}:{port}"
        resp = requests.get(f"{base}{self.health_endpoint}", timeout=5)
        if resp.status_code == 200:
            return self.parse_health(resp.json(), expected_prefill, expected_decode)
        if resp.status_code == 404:
            readyz = requests.get(f"{base}/readyz", timeout=5)
            if readyz.status_code != 200:
                return WorkerHealthResult(
                    ready=False,
                    message=f"/workers returned HTTP 404 and /readyz returned HTTP {readyz.status_code}",
                    prefill_expected=expected_prefill,
                    decode_expected=expected_decode,
                )
            models = requests.get(f"{base}/v1/models", timeout=5)
            model_data = models.json().get("data") if models.status_code == 200 else None
            if not model_data:
                return WorkerHealthResult(
                    ready=False,
                    message="/v1/models reports no routable models yet",
                    prefill_expected=expected_prefill,
                    decode_expected=expected_decode,
                )
            metrics_resp = requests.get(f"{base}/metrics", timeout=5)
            if metrics_resp.status_code == 200:
                return self.parse_metrics_health(metrics_resp.text, expected_prefill, expected_decode)
            return WorkerHealthResult(
                ready=False,
                message=f"/workers returned HTTP 404 and /metrics returned HTTP {metrics_resp.status_code}",
                prefill_expected=expected_prefill,
                decode_expected=expected_decode,
            )
        return WorkerHealthResult(
            ready=False,
            message=f"{self.health_endpoint} returned HTTP {resp.status_code}",
            prefill_expected=expected_prefill,
            decode_expected=expected_decode,
        )

    def build_bash_preamble(self, config: Any) -> str | None:
        """Expose a ``configs/sgl-router`` binary when reusing the model container, plus any ``setup_script``.

        Upstream ``lmsysorg/sgl-router`` is distroless (no ``/bin/sh``), so Pyxis/Enroot cannot
        boot it directly. When ``frontend.container_image`` is unset, prepending ``/configs`` to
        ``PATH`` lets a staged ``configs/sgl-router`` binary run in the model container (and
        override an older bundled binary) without a custom image. When ``frontend.container_image``
        is explicitly set, that image's own ``PATH`` takes precedence.
        """
        parts: list[str] = []
        if not getattr(getattr(config, "frontend", None), "container_image", None):
            parts.append('export PATH="/configs:$PATH"')
        setup = setup_script_preamble(config)
        if setup:
            parts.append(setup)
        return " && ".join(parts) if parts else None
