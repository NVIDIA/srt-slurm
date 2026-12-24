# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Frontend implementations for routing requests to backend workers.

Each module registers its implementation with ``@register_frontend("<type>")``;
importing it from here is what makes ``frontend.type: <type>`` resolvable.
``list_frontend_types()`` is the registry, ``none`` included.

Supported frontend types:
- custom: Any single server that binds the public port, with a configurable readiness probe
- dynamo: Dynamo frontend with NATS/etcd communication
- dynamo-direct: Dynamo frontend dialing native SGLang gRPC engines itself (--direct)
- infera: Infera router discovering self-registering SGLang workers through etcd
- llm-d: llm-d Endpoint Picker behind Envoy, with the P/D sidecar on decode workers
- sglang: Direct sglang.launch_server for a single aggregate worker (no router)
- sgl-router: SGLang's Rust router (sgl-router) in front of static workers
- sglang-router: SGLang Model Gateway router in front of static workers
- smg: Shepherd Model Gateway in front of any engine's static workers
- tilert-router: TileRT P/D router in front of vLLM prefill and TileRT decode
- trtllm_serve: Direct trtllm-serve worker or the disaggregated orchestrator
- vllm: Direct vLLM OpenAI server for aggregate jobs
- vllm-router: Official vLLM Router with static aggregate or P/D workers
"""

from srtctl.frontends.atomesh import AtomeshFrontend
from srtctl.frontends.base import (
    FRONTEND_NONE,
    Frontend,
    get_frontend,
    list_frontend_types,
    register_frontend,
)
from srtctl.frontends.custom import CustomFrontend
from srtctl.frontends.dynamic_frontend import DynamicFrontend
from srtctl.frontends.dynamo import DynamoFrontend
from srtctl.frontends.dynamo_direct import DynamoDirectFrontend
from srtctl.frontends.infera import InferaFrontend
from srtctl.frontends.llm_d import LLMDFrontend
from srtctl.frontends.sgl_router import SGLRouterFrontend
from srtctl.frontends.sglang import SGLangRouterFrontend
from srtctl.frontends.sglang_direct import SGLangFrontend
from srtctl.frontends.smg import SMGFrontend
from srtctl.frontends.tilert_router import TileRTRouterFrontend
from srtctl.frontends.trtllm_serve import TRTLLMServeFrontend
from srtctl.frontends.vllm import VLLMFrontend
from srtctl.frontends.vllm_router import VLLMRouterFrontend

__all__ = [
    "FRONTEND_NONE",
    "AtomeshFrontend",
    "CustomFrontend",
    "DynamicFrontend",
    "DynamoDirectFrontend",
    "DynamoFrontend",
    "Frontend",
    "InferaFrontend",
    "LLMDFrontend",
    "SGLRouterFrontend",
    "SGLangFrontend",
    "SGLangRouterFrontend",
    "SMGFrontend",
    "TRTLLMServeFrontend",
    "TileRTRouterFrontend",
    "VLLMFrontend",
    "VLLMRouterFrontend",
    "get_frontend",
    "list_frontend_types",
    "register_frontend",
]
