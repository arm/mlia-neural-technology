# SPDX-FileCopyrightText: Copyright 2023,2025-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Neural Accelerator Performance Estimator backend configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import click

from mlia.backend.config import BackendCliOption
from mlia.utils.filesystem import get_mlia_resource_dirs, get_mlia_resources

CONFIG_TO_CLI_OPTION: dict[str, BackendCliOption] = {
    "system_config": click.Option(
        ["--system-config"],
        default=None,
        type=click.Path(path_type=Path),
    ),
    "compiler_config": click.Option(
        ["--compiler-config"],
        default=None,
        type=click.Path(path_type=Path),
    ),
    "skip_trivial_ops": click.Option(
        ["--skip-trivial-ops"],
        is_flag=True,
        default=None,
    ),
    "dram_coverage_percent": click.Option(
        ["--dram-coverage-percent"],
        default=None,
        type=click.IntRange(1, 100),
        help="Minimum share of NX chain DRAM traffic covered by advice (default: 50%).",
    ),
    "dram_warning_percent": click.Option(
        ["--dram-warning-percent"],
        default=None,
        type=click.IntRange(1, 100),
        help=(
            "Minimum share for a unique leading chain to receive a warning "
            "(default: 40%)."
        ),
    ),
}


@dataclass
class NXPerformanceEstimatorConfig:
    """Configuration for the Neural Accelerator Performance Estimator."""

    DEFAULT = Path("default")

    system_config: str | Path
    compiler_config: str | Path
    skip_trivial_ops: bool = False
    dram_coverage_percent: int = 50
    dram_warning_percent: int = 40

    def __post_init__(self) -> None:
        """Validate percentages and convert string paths to Path objects."""
        for name in ("dram_coverage_percent", "dram_warning_percent"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 100:
                raise ValueError(f"{name} must be an integer from 1 to 100.")
        if not isinstance(self.system_config, Path):
            self.system_config = (
                Path(self.system_config)
                if self.system_config != "default"
                else "default"
            )
        if not isinstance(self.compiler_config, Path):
            self.compiler_config = (
                Path(self.compiler_config)
                if self.compiler_config != "default"
                else "default"
            )

    def set_config_dir(self, config_dir: Path) -> None:
        """Prepend config file paths (if relative) with the given config dir."""

        def make_absolute(config: str | Path) -> Path:
            if config == "default":
                return NXPerformanceEstimatorConfig.DEFAULT

            config_path = Path(config)
            if config_path.is_absolute():
                return config_path
            return config_dir / config_path

        self.system_config = make_absolute(self.system_config)
        self.compiler_config = make_absolute(self.compiler_config)


def get_nx_resource_dir() -> Path:
    """Get NX performance estimator resource directory."""
    for resources_dir in get_mlia_resource_dirs():
        candidate = resources_dir / "nx-performance-estimator"
        if candidate.exists():
            return candidate
    return get_mlia_resources() / "nx-performance-estimator"
