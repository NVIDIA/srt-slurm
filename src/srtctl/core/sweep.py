#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Parameter sweep generation for YAML configs.

This module generates multiple job configs from a sweep configuration by
expanding all combinations of sweep parameters.
"""

import copy
import itertools
import logging
from typing import Any

from marshmallow import ValidationError

from srtctl.contract.failures import RecipeInvalidError

logger = logging.getLogger(__name__)


def _vllm_parallelism_fits_allocation(config: dict[str, Any]) -> bool:
    """Check vLLM worlds against the resolved schema-2 worker allocations."""
    from dataclasses import replace

    from srtctl.backends.vllm import VLLMProtocol
    from srtctl.core.schema import BackendConfigField, ResourceConfig, RoleConfig, Topology
    from srtctl.frontends import get_frontend

    resources = ResourceConfig.Schema().load(config.get("resources", {}))
    roles = {name: RoleConfig.Schema().load(spec) for name, spec in config.get("roles", {}).items()}
    topology = Topology(roles, resources.gpus_per_node, resources.het_jobs)
    engine = BackendConfigField().deserialize(config["engine"]) if "engine" in config else None
    frontend = get_frontend((config.get("frontend") or {}).get("type", "dynamo"))

    for mode, role in roles.items():
        backend = role.engine if role.engine is not None else engine
        if not isinstance(backend, VLLMProtocol) or topology.workers(mode) < 1:
            continue
        backend = replace(backend, roles=roles)
        dp_size = backend._get_parallel_size(mode, "data-parallel-size")
        required_gpus = dp_size * backend._get_model_parallel_size(mode)
        allocated_gpus = topology.gpus_per_worker(mode)
        if required_gpus > allocated_gpus:
            return False
        if frontend.worker_api_port(mode) == "allocated" and dp_size > 1 and required_gpus != allocated_gpus:
            return False

    return True


def expand_template(template: Any, values: dict[str, Any]) -> Any:
    """Recursively expand template strings with values.

    Args:
        template: Template object (dict, list, str, or other)
        values: Dictionary of parameter values to substitute

    Returns:
        Expanded template with {param} placeholders replaced
    """
    if isinstance(template, dict):
        return {k: expand_template(v, values) for k, v in template.items()}
    elif isinstance(template, list):
        return [expand_template(item, values) for item in template]
    elif isinstance(template, str):
        result = template
        for key, value in values.items():
            placeholder = f"{{{key}}}"
            # Handle list values specially - convert to comma-separated string or keep as list
            if isinstance(value, list):
                # For YAML lists, we want to keep them as lists, not convert to string
                if placeholder in result and result == placeholder:
                    # If the entire string is just the placeholder, replace with the list
                    return value
                else:
                    # If it's embedded in a string, convert to comma-separated
                    result = result.replace(placeholder, ",".join(str(v) for v in value))
            else:
                result = result.replace(placeholder, str(value))
        return result
    else:
        return template


class SweepPointError(ValueError):
    """One sweep point failed validation; ``params`` names the point."""

    def __init__(self, params: dict[str, Any], error: Exception) -> None:
        super().__init__(f"sweep point {params}: {error}")
        self.params = params


def generate_sweep_configs(sweep_config: dict) -> list[tuple[dict, dict]]:
    """Generate all job configs from a sweep configuration.

    Each point is the sweep document minus ``sweep:``, with every ``{param}``
    placeholder substituted and a unique ``name``. It stays in the recipe layout
    the author wrote (``schema: 2``, ``engine:``, ``roles:``, ...), so the file
    ``srtctl apply`` writes for the job is a recipe like any other: the job's
    ``load_config`` applies the cluster defaults and the same validation as a
    hand-written recipe. Every point is loaded here first so a bad sweep fails
    before anything is submitted.

    Args:
        sweep_config: Config dict with 'sweep' section defining parameters

    Returns:
        List of (expanded_config, param_values) tuples
    """
    if "sweep" not in sweep_config:
        raise ValueError("Sweep config must have 'sweep' section")

    from srtctl.core.config import (
        expand_engine_config_defaults,
        load_cluster_config,
        require_current_schema,
        resolve_config_with_defaults,
    )
    from srtctl.core.schema import SrtConfig

    require_current_schema(sweep_config)
    cluster_config = load_cluster_config()
    schema = SrtConfig.Schema()

    # Extract sweep parameters
    sweep_params = sweep_config["sweep"]
    if not isinstance(sweep_params, dict):
        raise RecipeInvalidError(
            f"sweep: expected a mapping of parameter name to values, got {type(sweep_params).__name__}"
        )
    for name, values in sweep_params.items():
        if not isinstance(values, list):
            raise RecipeInvalidError(f"sweep.{name}: expected a list of values, got {type(values).__name__}")

    # Generate all combinations
    param_names = list(sweep_params.keys())
    param_values_list = [sweep_params[name] for name in param_names]

    configs = []
    filtered_count = 0
    for values in itertools.product(*param_values_list):
        # Create parameter dict for this combination
        params = dict(zip(param_names, values, strict=False))

        # Create a copy of the config without the sweep section
        config = copy.deepcopy(sweep_config)
        del config["sweep"]

        # Expand all template placeholders
        config = expand_template(config, params)

        # Generate a unique name for this config
        param_str = "_".join(f"{k}{v}" for k, v in params.items())
        config["name"] = f"{sweep_config['name']}_{param_str}"

        # Validate the point exactly as load_config will when it is submitted.
        try:
            resolved = resolve_config_with_defaults(config, cluster_config)
            expand_engine_config_defaults(resolved)
            # A Cartesian vLLM topology sweep can request a larger parallel world
            # than the GPUs allocated to a worker. Drop those variants before full
            # schema validation so one impossible combination does not abort the
            # entire sweep (notably for vllm-router, which validates DP eagerly).
            if not _vllm_parallelism_fits_allocation(resolved):
                filtered_count += 1
                continue

            schema.load(resolved)
        except (ValueError, ValidationError) as e:
            raise SweepPointError(params, e) from e

        configs.append((config, params))

    if filtered_count:
        logger.warning(
            "Filtered %d vLLM sweep combination(s) incompatible with worker GPU allocations",
            filtered_count,
        )
    if filtered_count and not configs:
        raise ValueError("Sweep has no runnable configurations after filtering vLLM parallelism")

    return configs
