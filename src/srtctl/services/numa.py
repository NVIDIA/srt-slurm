# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``options.numa`` of the Mooncake service kinds: bind a service's CPUs and memory to one NUMA node.

The command runs under ``runtime_scripts/numa_exec.py``, which sets the CPU
affinity and an MPOL_BIND memory policy and execs it, so images without numactl
can be bound too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from marshmallow import ValidationError

if TYPE_CHECKING:
    from srtctl.services.config import ServiceConfig

# runtime_scripts/ is mounted at /srtctl-runtime in every container.
NUMA_EXEC = "/srtctl-runtime/numa_exec.py"


@dataclass(frozen=True)
class NumaBinding:
    """``options.numa``: ``N``, or ``{node: N, membind: false}`` to bind the CPUs only.

    Attributes:
        node: NUMA node whose CPUs (and memory) the service runs on.
        membind: Also bind memory (MPOL_BIND); false where the container may not call set_mempolicy.
    """

    node: int
    membind: bool = True

    @classmethod
    def from_service(cls, service: ServiceConfig) -> NumaBinding | None:
        """The service's ``options.numa``, validated; None when the service has none."""
        raw = service.options.get("numa")
        if raw is None:
            return None
        node, membind = (raw.get("node"), raw.get("membind", True)) if isinstance(raw, dict) else (raw, True)
        if (
            (isinstance(raw, dict) and set(raw) - {"node", "membind"})
            or isinstance(node, bool)
            or not isinstance(node, int)
            or node < 0
            or not isinstance(membind, bool)
        ):
            raise ValidationError(
                f"services[{service.name}].options.numa must be a NUMA node number (int >= 0) or "
                f"{{node: int, membind: bool}}; got {raw!r}"
            )
        return cls(node, membind)


def numa_command(service: ServiceConfig) -> list[str]:
    """The ``numa_exec.py`` prefix for the service's command; empty without ``options.numa``."""
    binding = NumaBinding.from_service(service)
    if binding is None:
        return []
    return ["python3", NUMA_EXEC, *([] if binding.membind else ["--no-membind"]), str(binding.node)]
