# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import signal

import pytest


@pytest.fixture(autouse=True)
def private_srtctl_caches(monkeypatch, tmp_path_factory):
    """No test takes this machine's real host lease or builds into the user's environment cache."""
    root = tmp_path_factory.mktemp("srtctl-cache")
    monkeypatch.setenv("SRTCTL_LEASE_DIR", str(root / "leases"))
    monkeypatch.setenv("SRTCTL_ENV_CACHE_DIR", str(root / "envs"))
    monkeypatch.delenv("SRTCTL_ALLOW_SHARED_HOST", raising=False)


@pytest.fixture
def restore_signal_handlers():
    """Put back the SIGTERM/SIGINT handlers a test installs."""
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)
