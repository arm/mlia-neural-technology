# SPDX-FileCopyrightText: Copyright 2023, 2025-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Neural Accelerator Performance Estimator config."""

from __future__ import annotations

from pathlib import Path

import click
import pytest
from click.testing import CliRunner

import mlia.backend.options as backend_options
from mlia.backend.nx_performance_estimator.config import (
    NXPerformanceEstimatorConfig,
)
from mlia.backend.nx_performance_estimator.plugin import NXPerformanceEstimatorPlugin
from mlia.backend.registry import BackendRegistry
from mlia.target.neural_technology.config import NeuralTechnologyConfiguration


def test_nx_performance_estimator_set_config_dir_abs_path(tmp_path: Path) -> None:
    """Test for set_config_dir method."""
    sys_cfg, compiler_cfg = Path(tmp_path), Path(tmp_path)
    cfg = NXPerformanceEstimatorConfig(sys_cfg, compiler_cfg)

    cfg.set_config_dir(tmp_path)  # absoulte path
    assert cfg.system_config == tmp_path
    assert cfg.compiler_config == tmp_path


def test_nx_performance_estimator_set_config_dir_relative() -> None:
    """Test for set_config_dir method."""
    sys_cfg, compiler_cfg = Path("system-config"), Path("compiler-config")
    cfg = NXPerformanceEstimatorConfig(sys_cfg, compiler_cfg)

    config_dir = Path("config-dir")
    cfg.set_config_dir(config_dir)  # relative path
    assert cfg.system_config == config_dir.joinpath("system-config")
    assert cfg.compiler_config == config_dir.joinpath("compiler-config")


def test_nx_performance_estimator_set_config_dir_default() -> None:
    """Test for set_config_dir method."""
    sys_cfg, compiler_cfg = "default", "default"
    cfg = NXPerformanceEstimatorConfig(sys_cfg, compiler_cfg)

    config_dir = Path("config-dir")
    cfg.set_config_dir(config_dir)  # relative path
    assert cfg.system_config == NXPerformanceEstimatorConfig.DEFAULT
    assert cfg.compiler_config == NXPerformanceEstimatorConfig.DEFAULT


@pytest.mark.parametrize("enabled", [False, True])
def test_skip_trivial_ops_cli_flag(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """Discover a valueless flag without changing the existing path options."""
    registry = BackendRegistry()
    NXPerformanceEstimatorPlugin.register(registry)
    registry.plugin_interface_versions["nx-performance-estimator"] = (
        NXPerformanceEstimatorPlugin.plugin_interface_version
    )
    monkeypatch.setattr(backend_options, "registry", registry)
    specs = backend_options.discover_backend_option_specs()
    options = {spec["config_key"]: spec["click_option"] for spec in specs}
    assert options["skip_trivial_ops"].is_flag
    for name in ("system_config", "compiler_config"):
        assert isinstance(options[name].type, click.Path)

    received: dict[str, object] = {}
    command = click.Command(
        "check", params=list(options.values()), callback=received.update
    )
    args = ["--nx-performance-estimator.skip-trivial-ops"] if enabled else []
    result = CliRunner().invoke(command, args)
    assert result.exit_code == 0, result.output
    assert received["nx_performance_estimator_skip_trivial_ops"] is (
        True if enabled else None
    )
    assert NXPerformanceEstimatorConfig("default", "default").skip_trivial_ops is False


def test_dram_advice_needs_no_cli_or_profile_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing profiles can run performance analysis without advice settings."""
    registry = BackendRegistry()
    NXPerformanceEstimatorPlugin.register(registry)
    registry.plugin_interface_versions["nx-performance-estimator"] = (
        NXPerformanceEstimatorPlugin.plugin_interface_version
    )
    monkeypatch.setattr(backend_options, "registry", registry)
    options = {
        spec["config_key"] for spec in backend_options.discover_backend_option_specs()
    }
    assert options == {
        "system_config",
        "compiler_config",
        "skip_trivial_ops",
        "dram_coverage_percent",
        "dram_warning_percent",
    }

    profile = NeuralTechnologyConfiguration.load_data(
        {
            "target_type": "neural-technology",
            "config": {
                "backend": {
                    "nx-performance-estimator": {
                        "system_config": "default",
                        "compiler_config": "default",
                    }
                }
            },
        }
    )
    config = NXPerformanceEstimatorConfig(
        **profile.backend_config["nx-performance-estimator"]
    )
    assert config.system_config == "default"
    assert config.compiler_config == "default"
    assert config.dram_coverage_percent == 50
    assert config.dram_warning_percent == 40


def test_dram_threshold_cli_options_and_profile_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI percentages override optional target-profile values."""
    registry = BackendRegistry()
    NXPerformanceEstimatorPlugin.register(registry)
    registry.plugin_interface_versions["nx-performance-estimator"] = (
        NXPerformanceEstimatorPlugin.plugin_interface_version
    )
    monkeypatch.setattr(backend_options, "registry", registry)
    specs = backend_options.discover_backend_option_specs()
    options = {spec["config_key"]: spec["click_option"] for spec in specs}
    received: dict[str, object] = {}
    command = click.Command(
        "check", params=list(options.values()), callback=received.update
    )
    result = CliRunner().invoke(
        command,
        [
            "--nx-performance-estimator.dram-coverage-percent",
            "75",
            "--nx-performance-estimator.dram-warning-percent",
            "60",
        ],
    )
    assert result.exit_code == 0, result.output
    assert received["nx_performance_estimator_dram_coverage_percent"] == 75
    assert received["nx_performance_estimator_dram_warning_percent"] == 60

    profile = NeuralTechnologyConfiguration.load_data(
        {
            "target_type": "neural-technology",
            "config": {
                "backend": {
                    "nx-performance-estimator": {
                        "system_config": "default",
                        "compiler_config": "default",
                        "dram_coverage_percent": 25,
                        "dram_warning_percent": 40,
                    }
                }
            },
        },
        {
            "nx-performance-estimator": {
                "dram_coverage_percent": received[
                    "nx_performance_estimator_dram_coverage_percent"
                ],
                "dram_warning_percent": received[
                    "nx_performance_estimator_dram_warning_percent"
                ],
            }
        },
    )
    config = NXPerformanceEstimatorConfig(
        **profile.backend_config["nx-performance-estimator"]
    )
    assert (config.dram_coverage_percent, config.dram_warning_percent) == (75, 60)


@pytest.mark.parametrize("value", [0, 101, -1, True, 1.5, "50", None])
@pytest.mark.parametrize("name", ["dram_coverage_percent", "dram_warning_percent"])
def test_dram_threshold_rejects_invalid_profile_values(
    name: str, value: object
) -> None:
    """Invalid profile percentages fail with the setting name."""
    with pytest.raises(ValueError, match=name):
        NXPerformanceEstimatorConfig("default", "default", **{name: value})


def test_dram_threshold_accepts_percentage_boundaries() -> None:
    """Both endpoint percentages are valid in a profile configuration."""
    config = NXPerformanceEstimatorConfig(
        "default", "default", dram_coverage_percent=1, dram_warning_percent=100
    )
    assert (config.dram_coverage_percent, config.dram_warning_percent) == (1, 100)


@pytest.mark.parametrize("value", ["0", "101", "abc"])
def test_dram_threshold_cli_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Click rejects out-of-range and non-integer percentages."""
    registry = BackendRegistry()
    NXPerformanceEstimatorPlugin.register(registry)
    registry.plugin_interface_versions["nx-performance-estimator"] = (
        NXPerformanceEstimatorPlugin.plugin_interface_version
    )
    monkeypatch.setattr(backend_options, "registry", registry)
    options = {
        spec["config_key"]: spec["click_option"]
        for spec in backend_options.discover_backend_option_specs()
    }
    command = click.Command("check", params=[options["dram_coverage_percent"]])
    result = CliRunner().invoke(
        command, ["--nx-performance-estimator.dram-coverage-percent", value]
    )
    assert result.exit_code != 0
    assert "dram-coverage-percent" in result.output


@pytest.mark.parametrize(
    "name",
    ["neural-technology", "NX-peak-12SC-8NX-600MHz", "NX-sustained-12SC-8NX-350MHz"],
)
def test_bundled_profiles_have_no_dram_advice_settings(name: str) -> None:
    """Bundled profiles rely on the optional advice threshold defaults."""
    profile = NeuralTechnologyConfiguration.load_profile(name)
    options = profile.backend_config["nx-performance-estimator"]
    assert "dram_hotspot_min_kib" not in options
    assert "dram_outlier_min_chains" not in options
    assert "dram_coverage_percent" not in options
    assert "dram_warning_percent" not in options
    config = NXPerformanceEstimatorConfig(**options)
    assert (config.dram_coverage_percent, config.dram_warning_percent) == (50, 40)
