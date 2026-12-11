# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Package runtime resources and expand the NX execution profiles."""

from pathlib import Path

import tomlkit
from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from mlia.runtime.build import runtime_resource_files


def _stage(operation: str, runtime: str, provider: str) -> dict[str, str]:
    """Bind an operation to the runtime supplied by its provider."""
    return {
        "operation": operation,
        "runtime": f"arm/{runtime}/public@{{version}}",
        "provider_package": provider,
    }


def _profile_files(root: Path, target: str) -> dict[str, str]:
    """Emit the standalone catalogs consumed by MLIA for each input pipeline."""
    nx = "mlia-neural-technology"
    pytorch = "mlia-converters-pytorch"
    reader = {"reader": _stage("vgf/read", "vgf-reader", nx)}
    estimate = {**reader, "execute": _stage("nx/execute", "nx", nx)}
    prepare = {"prepare": _stage("nx/prepare", "nx", nx), **estimate}
    estimator = "nx-performance-estimator"
    profiling = "neural-technology-profiling-data"
    profiles = [
        ("nx-vgf", estimator, ["vgf"], estimate),
        ("nx-tosa", estimator, ["tosa", "tosamlir", "mlirbc"], prepare),
        ("nx/vgf-profiling", profiling, ["vgf"], reader),
        (
            "nx/profiling",
            profiling,
            ["etrecord", "bin"],
            {
                "artifacts": _stage("pytorch/read-artifacts", "pytorch", pytorch),
                **reader,
            },
        ),
    ]
    for suffix, converter in (
        ("pt2", _stage("pytorch/pt2-to-tosa", "pytorch", pytorch)),
        ("pte", _stage("pytorch/pte-to-delegate", "pytorch", pytorch)),
        ("tflite", _stage("litert/tflite-to-tosa", "litert", "mlia-converters-litert")),
    ):
        profiles.append(
            (f"nx-{suffix}", estimator, [suffix], {"convert": converter, **prepare})
        )

    directory = root / "build/nx-profiles"
    directory.mkdir(parents=True, exist_ok=True)
    prefix = Path("src") if target == "sdist" else Path()
    # Carry this source file's SPDX header into each generated resource.
    header = "\n".join(Path(__file__).read_text(encoding="utf-8").splitlines()[:2])
    files = {}
    for name, backend, inputs, stages in profiles:
        profile = directory / (name.replace("/", "-") + ".profile.toml")
        profile.write_text(
            header
            + "\n\n"
            + tomlkit.dumps(
                {
                    "schema_version": 1,
                    "id": f"arm/{name}",
                    "backend": backend,
                    "default": True,
                    "inputs": inputs,
                    "stages": stages,
                }
            ),
            encoding="utf-8",
        )
        files[str(profile)] = str(
            prefix / "mlia/resources/runtimes/arm/nx/profiles" / profile.name
        )
    return files


class RuntimeBuildHook(BuildHookInterface):
    """Bind runtime resources to this provider's resolved wheel version."""

    def initialize(self, version: str, build_data: dict) -> None:
        """Include the verified isolated runtime resources."""
        root = Path(self.root)
        force_include = build_data.setdefault("force_include", {})
        force_include.update(
            runtime_resource_files(
                root, self.metadata.name, self.metadata.version, self.target_name
            )
        )
        if not (root / "PKG-INFO").is_file():
            force_include.update(_profile_files(root, self.target_name))
