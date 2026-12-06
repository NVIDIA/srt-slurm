# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pre-schema normalizer: the declared ``mooncake-master`` services set ``engine.mooncake_kv_store``.

This runs on the raw recipe dict before ``SrtConfig`` loads it: the recipe
declares the master under ``services:``, and the consumers of
``engine.mooncake_kv_store`` read the field this fills. The declared entry stays
in the list: ``effective_services`` then treats it as an override of the
implicit one.
"""

from __future__ import annotations

from typing import Any

from srtctl.services.mooncake import PRIMARY_ONLY_OPTION_KEYS, primary_of


def expand_services(config: dict[str, Any]) -> dict[str, Any]:
    """Map the primary ``mooncake-master`` service onto ``engine.mooncake_kv_store``, in place.

    The primary is the only enabled master, else the one named ``mooncake-master``
    (``services/mooncake.py``). With several masters and no primary, the field is
    still set, so the engine wires Mooncake in and its validation decides whether it
    reads a master it cannot name.
    """
    services = config.get("services")
    if not isinstance(services, list):
        return config
    declared = [s for s in services if isinstance(s, dict)]

    masters = [s for s in declared if s.get("type") == "mooncake-master" and s.get("enabled", True)]
    if masters:
        primary_name = primary_of([str(m.get("name")) for m in masters])
        primary = next((m for m in masters if m.get("name") == primary_name), None)
        for master in masters:
            if master is primary:
                continue
            for key in PRIMARY_ONLY_OPTION_KEYS:
                if key in (master.get("options") or {}):
                    raise ValueError(
                        f"services[{master.get('name')}].options.{key} only applies to the primary mooncake-master "
                        "(the only one, or the one named 'mooncake-master')"
                    )
        source = primary if primary is not None else masters[0]
        for master in masters:
            if master.get("container") and master.get("container") != source.get("container"):
                raise ValueError(
                    f"services[{master.get('name')}].container differs from services[{source.get('name')}]; all "
                    "mooncake-master services share engine.mooncake_kv_store.container"
                )
        engine_raw = config.get("engine")
        engine: dict[str, Any]
        if engine_raw is None:
            roles = config.get("roles")
            if isinstance(roles, dict) and any(
                isinstance(spec, dict) and spec.get("engine") is not None for spec in roles.values()
            ):
                raise ValueError(
                    "a mooncake-master service needs a top-level engine; role-specific engines do not support it"
                )
            engine = {"type": "sglang"}
        elif isinstance(engine_raw, str):
            engine = {"type": engine_raw}
        elif isinstance(engine_raw, dict):
            engine = engine_raw
        else:
            raise TypeError("engine must be a type string or a mapping")
        config["engine"] = engine
        mapped: dict[str, Any] = {}
        if source.get("container"):
            mapped["container"] = source["container"]
        if primary is not None:
            if primary.get("args"):
                mapped["master_extra_args"] = list(primary["args"])
            store_config = (primary.get("options") or {}).get("store_config")
            if store_config:
                mapped["store_config"] = store_config
            options = primary.get("options") or {}
            if "device_names_by_gpu" in options:
                if engine.get("type") == "atom":
                    raise ValueError(f"services[{primary.get('name')}].options.device_names_by_gpu is vLLM-only")
                mapped["device_names_by_gpu"] = options["device_names_by_gpu"]
        engine["mooncake_kv_store"] = mapped
    return config
