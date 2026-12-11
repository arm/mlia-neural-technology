# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Use the shared optional helper for these runtime package builds."""

import re
from pathlib import Path

from mlia.runtime.build import RuntimePackageBuildHook as BaseRuntimePackageBuildHook
from packaging import tags


MINIMUM_GLIBC = (2, 39)  # Ubuntu 24.04


def _linux_wheel_tag() -> str:
    """Preserve the native Python ABI and enforce the minimum Linux baseline."""
    for tag in tags.sys_tags():
        match = re.fullmatch(r"manylinux_(\d+)_(\d+)_(.+)", tag.platform)
        if match:
            # A newer build host may introduce newer glibc requirements.
            # Never advertise a baseline older than that host supports.
            major, minor = max(MINIMUM_GLIBC, (int(match[1]), int(match[2])))
            return str(
                tags.Tag(
                    tag.interpreter,
                    tag.abi,
                    f"manylinux_{major}_{minor}_{match[3]}",
                )
            )
    raise RuntimeError("Linux wheels must be built on a glibc-based system.")


class RuntimePackageBuildHook(BaseRuntimePackageBuildHook):
    """Preserve the native reader's CPython ABI and minimum glibc."""

    def initialize(self, version: str, build_data: dict) -> None:
        """Tag the reader wheel for the native extension it contains."""
        super().initialize(version, build_data)
        project = Path(self.root)
        if project.name == "vgf-reader":
            build_data["tag"] = _linux_wheel_tag()


def get_build_hook():
    """Select the NX hook for Hatch plugin discovery."""
    return RuntimePackageBuildHook
