# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safe YAML for plain data. Comment-preserving edits use yaml_utils instead."""

from typing import IO, TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING or not yaml.__with_libyaml__:
    from yaml import SafeDumper, SafeLoader
else:
    from yaml import CSafeDumper as SafeDumper
    from yaml import CSafeLoader as SafeLoader


def yaml_load(stream: str | bytes | IO[str]) -> Any:
    return yaml.load(stream, Loader=SafeLoader)


def yaml_dump(data: Any, *, sort_keys: bool = True) -> str:
    return yaml.dump(data, Dumper=SafeDumper, default_flow_style=False, sort_keys=sort_keys)
