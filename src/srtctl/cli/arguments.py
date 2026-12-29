# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared CLI defaults and flags that can be read without loading command implementations."""

import argparse
from pathlib import Path

# Installing a couple of pip packages and writing a ~7 GB squashfs; the cluster
# default (hours) would hold a node far longer than this needs.
BAKE_DEFAULT_TIME_LIMIT = "0:30:00"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_DB_PATH = Path("~/.local/state/srtctl/status.db")
DEFAULT_TOKEN_ENV = "SRTCTL_STATUS_TOKEN"
DEFAULT_READ_TOKEN_ENV = "SRTCTL_STATUS_READ_TOKEN"


def add_status_server_arguments(parser: argparse.ArgumentParser) -> None:
    """Flags shared by ``srtctl status-server`` and the standalone ``main``."""
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Bind address (default: {DEFAULT_HOST}; use 0.0.0.0 so compute nodes can reach it)",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Listen port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help=f"SQLite file for jobs and events (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--token-env",
        default=DEFAULT_TOKEN_ENV,
        metavar="VAR",
        help=f"Environment variable holding the write token; grants every route (default: {DEFAULT_TOKEN_ENV})",
    )
    parser.add_argument(
        "--read-token-env",
        default=DEFAULT_READ_TOKEN_ENV,
        metavar="VAR",
        help=f"Environment variable holding a read-only token for GET routes (default: {DEFAULT_READ_TOKEN_ENV})",
    )
    parser.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Listen beyond loopback with no token set; only for a network that is trusted end to end",
    )
    parser.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help=(
            "Let the UI served from this origin call the API from a browser (repeatable; "
            "'*' allows any origin, including a page opened from a file). Read-only routes only. Off by default"
        ),
    )
