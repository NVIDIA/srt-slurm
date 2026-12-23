# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The loaded srtslurm.yaml mapping and what it records about the file it came from.

Its own module so both ``core/config.py`` (which builds it) and ``core/telemetry_defaults.py``
(which reads ``source_path``) can check it with ``isinstance`` without importing each other.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


class ClusterSettings(dict[str, Any]):
    """srtslurm.yaml as ``load_cluster_config`` (core/config.py) returns it, plus what the dump loses about the file.

    The mapping is the ``ClusterConfig`` dump, so every field is present with its built-in value
    whether or not the file set it: an unset ``default_gpu_exporter`` reads as the built-in DCGM
    exporter, and an unset ``default_nvswitch_exporter`` reads ``None`` exactly as a written
    ``null`` does. ``written_keys`` keeps the keys the file itself wrote; ``cluster_wrote`` (core/config.py)
    reads it. ``source_path`` is the file the mapping was loaded from (None for one that was not
    loaded from a file), so a path the file names is resolved against that file without looking
    srtslurm.yaml up a second time. Both are attributes, not keys, so the mapping still holds
    ``ClusterConfig`` fields only.

    Why ``written_keys`` exists: srtctl has two built-in GPU exporter images on purpose. The
    ``ClusterConfig`` fallback (``DEFAULT_DCGM_EXPORTER`` in core/schema.py) stays what the
    Tachometer and a recipe's own ``telemetry.enabled: true`` block inherit, so they run what
    they ran before the power telemetry default existed. Only a block the default fills takes the
    exporter of its table row, and it may do so only when srtslurm.yaml left
    ``default_gpu_exporter`` out. The dump cannot show that (the fallback is always there), so the
    raw keys are recorded here.
    """

    written_keys: frozenset[str]
    source_path: Path | None

    def __init__(
        self,
        values: Mapping[str, Any] | None = None,
        *,
        written_keys: frozenset[str] = frozenset(),
        source_path: Path | None = None,
    ) -> None:
        super().__init__(values or {})
        self.written_keys = written_keys
        self.source_path = source_path
