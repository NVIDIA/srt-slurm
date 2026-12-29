# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use the standard library TOML reader where available."""

from typing import TYPE_CHECKING

try:
    import tomllib  # ty: ignore[unresolved-import]  # ty targets Python 3.10
except ImportError:
    if not TYPE_CHECKING:
        import tomli as tomllib

__all__ = ["tomllib"]
