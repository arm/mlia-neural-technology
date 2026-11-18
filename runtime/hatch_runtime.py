# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Package runtime resources and the frontend profiling reader."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from mlia.runtime.build import runtime_resource_files
from packaging import tags


class RuntimeBuildHook(BuildHookInterface):
    """Bind runtime resources to this provider's resolved wheel version."""

    def initialize(self, version: str, build_data: dict) -> None:
        """Include verified runtimes and the native reader used by profiling."""
        root = Path(self.root)
        force_include = build_data.setdefault("force_include", {})
        force_include.update(
            runtime_resource_files(
                root, self.metadata.name, self.metadata.version, self.target_name
            )
        )
        if (root / "CMakeLists.txt").is_file():
            import importlib.util

            spec = importlib.util.spec_from_file_location(
                "nx_native_build", root / "hatch_build.py"
            )
            assert spec is not None and spec.loader is not None
            native = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(native)
            if (root / "PKG-INFO").is_file():
                candidates = list(
                    (root / "src/mlia/_vendor/neural_technology").glob("vgfpy*.so")
                )
                if len(candidates) != 1:
                    raise ValueError(
                        "Source distribution must contain its prepared VGF reader"
                    )
                binding = candidates[0]
                tag_file = binding.parent / "vgfpy-wheel-tag.txt"
                native_tag = tag_file.read_text(encoding="utf-8").strip()
                if native_tag not in {str(tag) for tag in tags.sys_tags()}:
                    raise ValueError(
                        f"Prepared VGF reader ({native_tag}) is incompatible with this "
                        "build host; build from a source checkout on the intended host"
                    )
            else:
                binding = native._build_vgfpy(root)
                native_tag = native._linux_wheel_tag()
                tag_file = binding.parent / "vgfpy-wheel-tag.txt"
                tag_file.write_text(native_tag, encoding="utf-8")
            prefix = "src/" if self.target_name == "sdist" else ""
            force_include[str(binding)] = (
                f"{prefix}mlia/_vendor/neural_technology/{binding.name}"
            )
            if self.target_name == "sdist":
                force_include[str(tag_file)] = (
                    f"{prefix}mlia/_vendor/neural_technology/{tag_file.name}"
                )
            if self.target_name == "wheel":
                build_data["tag"] = native_tag
                build_data["pure_python"] = False
