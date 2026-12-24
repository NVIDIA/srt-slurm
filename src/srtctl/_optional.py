# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installation hints and console entry points for optional features."""


class MissingExtraError(ImportError):
    def __init__(self, feature: str, extra: str) -> None:
        super().__init__(
            f"{feature} requires the {extra} extra. "
            f"Run uv sync --no-dev --extra {extra} or uv pip install 'srtctl[{extra}]'."
        )


def interactive() -> None:
    try:
        from srtctl.cli.interactive import main
    except MissingExtraError as exc:
        raise SystemExit(str(exc)) from None
    main()


def mcp() -> None:
    try:
        from srtctl.mcp.server import main
    except MissingExtraError as exc:
        raise SystemExit(str(exc)) from None
    main()
