# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The environment a process gets when it must not see the one srtctl was started from.

A container gives a process the image's environment. Under ``launcher: host`` nothing does:
an ``LLAMA_ARG_*`` or ``PYTHONPATH`` left in the shell that ran ``srtctl apply``, a
``~/.config`` file or a user site-package changes what a job measures, and no artifact of
the run shows it. ``isolated_environment`` starts from an allowlist instead, with a
system-only ``PATH`` and a private home. ``core/host.py`` uses it for the job's processes
(``host_isolation: strict``) and ``core/provision.py`` for the commands that build an environment.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

SYSTEM_PATH = ("/usr/local/bin", "/usr/bin", "/bin")
# macOS /etc/paths also includes /usr/sbin and /sbin (where sysctl, system_profiler, lsof live).
_DARWIN_SYSTEM_SBIN = ("/usr/sbin", "/sbin")
_HOMEBREW_BIN = "/opt/homebrew/bin"

# Variables that say where the machine's locale, devices, model cache, credentials and network
# are, not how an engine should behave.
ALLOWED_VARIABLES = frozenset(
    {
        "LANG",
        "TERM",
        "TZ",
        "USER",
        "LOGNAME",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_ENDPOINT",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "all_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
    }
)
ALLOWED_PREFIXES = ("LC_",)

# Where git and ssh find the user's credentials: ~/.netrc, ~/.gitconfig and ~/.ssh, git's own files under
# XDG_CONFIG_HOME, and the ssh agent. For a launch that clones a private repository, not for an engine.
GIT_CREDENTIAL_VARIABLES = ("HOME", "XDG_CONFIG_HOME", "SSH_AUTH_SOCK", "GIT_SSH_COMMAND")

# ``bash -l`` (a ``benchmark.type: custom`` command) runs /etc/profile, which on Debian and macOS
# replaces or reorders PATH. The private home's .bash_profile puts this one back; ``HostLauncher`` updates
# it after a launch's preambles, whose additions to PATH the login shell would lose otherwise.
LOGIN_PATH_ENV = "SRTCTL_LOGIN_PATH"
_BASH_PROFILE = f'[ -z "${{{LOGIN_PATH_ENV}-}}" ] || export PATH="${LOGIN_PATH_ENV}"\n'

# Machine-wide files an engine reads before its environment and command line, so no environment can
# switch them off. llama.cpp: common/arg.cpp, common_params_apply_system_config (d3c3e242c16b).
SYSTEM_CONFIG_FILES = (Path("/etc/llama.cpp/config.ini"),)


def is_allowed(name: str) -> bool:
    """Whether a variable of the caller's environment reaches an isolated process."""
    return name in ALLOWED_VARIABLES or name.startswith(ALLOWED_PREFIXES)


def system_path() -> list[str]:
    """The directories of a system-only ``PATH``; Homebrew's and ``/usr/sbin``/``/sbin`` on macOS."""
    if sys.platform == "darwin":
        homebrew = [_HOMEBREW_BIN] if os.path.isdir(_HOMEBREW_BIN) else []
        return [*homebrew, *SYSTEM_PATH, *_DARWIN_SYSTEM_SBIN]
    return list(SYSTEM_PATH)


def user_cache_home(base: Mapping[str, str]) -> str:
    return base.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")


def huggingface_home(base: Mapping[str, str]) -> str:
    """The Hugging Face cache ``base`` uses, so a private home does not download every model again."""
    return base.get("HF_HOME") or os.path.join(user_cache_home(base), "huggingface")


def make_private_home(home: Path) -> None:
    """Create ``home`` with its XDG directories and the profile that keeps ``PATH`` in login shells."""
    for directory in (home, home / ".config", home / ".cache"):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    (home / ".bash_profile").write_text(_BASH_PROFILE)


def isolated_environment(
    base: Mapping[str, str],
    *,
    home: Path,
    tmp: Path,
    path: Iterable[str],
    keep: Iterable[str] = (),
) -> dict[str, str]:
    """The allowlisted part of ``base``, a private ``home`` and ``tmp``, and ``path``.

    ``keep`` names further variables a launch asks for. They are as in ``base``, unset included, also those
    that would be private otherwise.
    User site-packages are off, and pip refuses to install outside a virtualenv.
    """
    env = {name: value for name, value in base.items() if is_allowed(name)}
    env["HF_HOME"] = huggingface_home(base)
    env["HOME"] = str(home)
    env["XDG_CONFIG_HOME"] = str(home / ".config")
    env["XDG_CACHE_HOME"] = str(home / ".cache")
    env["TMPDIR"] = str(tmp)
    env["PYTHONNOUSERSITE"] = "1"
    env["PIP_REQUIRE_VIRTUALENV"] = "1"
    env["PATH"] = env[LOGIN_PATH_ENV] = os.pathsep.join(path)
    for name in keep:
        if name in base:
            env[name] = base[name]
        else:
            env.pop(name, None)
    return env
