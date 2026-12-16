# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage names and outcomes for the runtime events the in-job coordinator writes."""

from enum import Enum

EVENTS_SCHEMA_VERSION = 1


class EventStage(str, Enum):
    """Coordinator stages that emit runtime events."""

    PREFLIGHT = "preflight"
    HEAD_INFRASTRUCTURE = "head_infrastructure"
    SERVICES = "services"
    MODEL = "model"
    WORKERS = "workers"
    FRONTEND = "frontend"
    READINESS = "readiness"
    BENCHMARK = "benchmark"
    EVAL = "eval"
    CLEANUP = "cleanup"


class StageOutcome(str, Enum):
    """How a stage finished."""

    SUCCESS = "success"
    FAILED = "failed"
    UNKNOWN = "unknown"
