# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Append-only JSON-lines file with rotation and an optional prefixed stdout copy."""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class JsonlLog:
    """One JSON object per line; writes never raise."""

    def __init__(self, path: Path, *, prefix: str, file: bool = True, stdout: bool = False) -> None:
        self.path = path
        self.prefix = prefix
        self.file = file
        self.stdout = stdout

    def rotate(self) -> None:
        """Move an existing file to the next free ``<stem>.<N><suffix>``."""
        if not self.path.exists():
            return
        n = 1
        while (rotated := self.path.with_name(f"{self.path.stem}.{n}{self.path.suffix}")).exists():
            n += 1
        try:
            self.path.rename(rotated)
        except OSError as e:
            logger.warning("Could not rotate %s: %s", self.path, e)

    def append(self, record: dict[str, Any]) -> None:
        """Write the record to the file and/or stdout."""
        line = json.dumps(record)
        if self.file:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as f:
                    f.write(line + "\n")
            except OSError as e:
                logger.warning(
                    "Could not write %s record to %s: %s", self.prefix.removeprefix("SRT_").lower(), self.path, e
                )
        if self.stdout:
            print(f"{self.prefix} {line}", flush=True)
