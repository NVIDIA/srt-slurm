# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker contracts shared by routers of native vLLM servers."""

from typing import Any


def validate_mooncake_workers(config: Any, *, rank_server_prefill_dp: bool = False) -> None:
    """A router caching bootstrap engine IDs needs matching, stable P/D workers.

    ``rank_server_prefill_dp`` admits a prefill DP pool served as one vLLM server per
    DP rank (``data-parallel-external-lb``). Each rank then runs its own Mooncake
    bootstrap server, whose ``/query`` maps its only engine to rank 0, so a router
    that knows nothing of vLLM DP ranks still pairs every decode with the engine
    that ran its prefill. Behind one internal-LB API server the router would have to
    pin the rank (``X-data-parallel-rank``) and learn the DP size, which no supported
    router does for vLLM yet.
    """
    backend = config.backend
    if config.topology.num_agg:
        raise ValueError("the Mooncake connector requires a prefill/decode topology; aggregate workers transfer no KV")
    connectors = {mode: backend.bootstrap_connector(mode) for mode in ("prefill", "decode")}
    if connectors["prefill"] != connectors["decode"]:
        names = ", ".join(f"{mode}={backend.kv_connector_classes(mode)}" for mode in connectors)
        raise ValueError(f"the Mooncake connector must be set on both prefill and decode; got {names}")
    if config.health_check is None:
        raise ValueError("the Mooncake connector requires health_check so prefill registers before the Router starts")
    if config.topology.worker_restart("prefill").enabled:
        raise ValueError(
            "the Mooncake connector requires prefill restart: never; the Router caches engine IDs at startup"
        )
    if backend.parallel_size("prefill", "data-parallel-size") > 1:
        if not rank_server_prefill_dp:
            raise ValueError("the Mooncake connector currently requires prefill data-parallel-size: 1")
        if not backend.is_external_lb("prefill"):
            raise ValueError(
                "the Mooncake connector requires prefill data-parallel-size: 1 or "
                "roles.prefill.args.data-parallel-external-lb: true (one vLLM server and bootstrap port per DP "
                "rank); one internal-LB prefill server needs a router that pins vLLM DP ranks"
            )
