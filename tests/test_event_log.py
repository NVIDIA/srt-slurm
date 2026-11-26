# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the runtime events contract and ``reporting.events`` configuration."""

from srtctl.core.schema import ReportingConfig, ReportingEventsConfig


def test_reporting_events_config_defaults_and_yaml():
    defaults = ReportingEventsConfig()
    assert defaults.file is True and defaults.stdout is False

    reporting = ReportingConfig.Schema().load({"events": {"stdout": True}})
    assert reporting.events.stdout is True and reporting.events.file is True
    assert ReportingConfig.Schema().load({}).events is None
