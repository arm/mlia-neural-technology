# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Convert TOSA inputs and run GCPE on prepared VGF segments."""

import os
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path
from typing import Any


def prepare(request: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert TOSA in the runtime that owns the model-converter."""
    payload = request["payload"]
    model, vgf, operators = _prepare_model(
        Path(payload["model"]), Path(request["output_dir"]), set(payload["categories"])
    )
    return {"model": str(model), "vgf": str(vgf), "tosa_operators": operators}, [
        _artifact(path, "model") for path in {model, vgf}
    ]


def run(request: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Estimate the single-graph VGFs produced by the selected reader."""
    payload = request["payload"]
    outputs = []
    artifacts: list[dict[str, Any]] = []
    for index, path in enumerate(payload["models"]):
        work = Path(request["output_dir"]) / f"segment-{index}"
        work.mkdir()
        command = [
            str(
                resources.files("mlia_runtime_assets")
                / "tools/graph-compiler-performance-estimator"
            ),
            "-i",
            path,
            "-o",
            "result",
        ]
        for key, flag in (("system_config", "-s"), ("compiler_config", "-c")):
            value = payload.get(key, "default")
            if value != "default":
                config = work / f"{key}.ini"
                shutil.copyfile(value, config)
                command.extend([flag, str(config)])
        subprocess.run(command, cwd=work, check=True)
        files = {
            "debug_database": str(work / "result_debug_database.dat"),
            "performance_database": str(work / "result_performance_database.dat"),
            "model_performance": str(work / "result_network_performance_summary.json"),
        }
        outputs.append(files)
        artifacts.extend(_artifact(Path(path), kind) for kind, path in files.items())
    return {"outputs": outputs}, artifacts


def _prepare_model(
    source: Path, output: Path, categories: set[str]
) -> tuple[Path, Path, Any]:
    """Copy VGF input or convert TOSA and retain its operator diagnostics."""
    local = output / source.name
    shutil.copyfile(source, local)
    operators = None
    if local.suffix.lower() == ".vgf":
        model = vgf = local
    else:
        if local.suffix.lower() not in {".tosa", ".tosamlir", ".mlirbc"}:
            raise ValueError(f"NX requires TOSA or VGF input, got {local.suffix}")
        from mlia.backend.ml_sdk_model_converter.tosa_preparation import (
            prepare_tosa_model,
        )
        from mlia.backend.ml_sdk_model_converter.tosa_reader import (
            read_tosa_flatbuffer_ops,
            read_tosa_mlir_ops,
        )

        model = local
        converter_input = source
        if "compatibility" in categories:
            model = prepare_tosa_model(local, output)
            converter_input = model
            facts = (
                read_tosa_mlir_ops(model)
                if model.suffix == ".tosamlir"
                else read_tosa_flatbuffer_ops(model)
            )
            operators = {
                str(key): {
                    "name": value.name,
                    "loc": value.loc,
                    "type": value.type.name if value.type else None,
                }
                for key, value in facts.items()
            }
        vgf = output / f"{model.stem}.vgf"
        subprocess.run(
            [
                str(Path(sys.executable).parent / "model-converter"),
                "-i",
                str(converter_input),
                "-o",
                str(vgf),
                "--emit-debug-info",
            ],
            check=True,
        )

    return model, vgf, operators


def _artifact(path: Path, kind: str) -> dict[str, Any]:
    """Describe an output file for the runtime result envelope."""
    result = {"path": str(path), "kind": kind}
    if kind == "model":
        result["representation"] = path.suffix.lstrip(".")
    return result


def validate_runtime(request: dict[str, Any]) -> None:
    """Check the complete NX toolchain before publishing runtime readiness."""
    import importlib

    if request["operation"] not in {"nx/execute", "nx/prepare"}:
        raise ValueError(f"Unsupported NX operation: {request['operation']}")
    importlib.import_module("tosa_serializer")
    for executable in (
        Path(sys.executable).parent / "model-converter",
        (resources.files("mlia_runtime_assets"))
        / "tools/graph-compiler-performance-estimator",
    ):
        if not executable.is_file():
            raise ValueError(f"Provisioned NX runtime is missing {executable.name}")
        if not os.access(str(executable), os.X_OK):
            raise ValueError(
                f"Provisioned NX runtime tool is not executable: {executable}. "
                "Check its execute permissions."
            )
