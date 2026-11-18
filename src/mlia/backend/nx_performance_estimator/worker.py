# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Collect NX model facts and native tool outputs in one isolated invocation.

Database parsing, metrics, compatibility interpretation and advice stay in the
consuming target plugin. Internal preparation steps are not profile operations.
"""

import base64
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from importlib import resources
from pathlib import Path
from typing import Any


def run(request: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Prepare the model, run GCPE for each graph segment and return its output files."""
    if request["operation"] != "nx/execute":
        raise ValueError(f"Unsupported NX operation: {request['operation']}")
    payload = request["payload"]
    categories = set(payload["categories"])
    if not categories or not categories <= {"compatibility", "performance"}:
        raise ValueError(f"Unsupported NX analysis categories: {categories}")
    source = Path(payload["model"])
    if not source.is_file():
        raise ValueError(f"Input model does not exist: {source}")
    output = Path(request["output_dir"])
    model, vgf, operators = _prepare_model(source, output, categories)

    import vgfpy
    from mlia.backend.nx_performance_estimator.vgf import _prepare_gcpe_compatible_vgfs

    segment_dir = output / "segments"
    segment_dir.mkdir()
    segments = _prepare_gcpe_compatible_vgfs(vgf, segment_dir, vgfpy)
    if not segments:
        raise ValueError("No VGF graph segments found for NX execution")
    records, artifacts = [], []
    for segment in segments:
        record, files = _collect_segment(segment, output, payload)
        records.append(record)
        artifacts.extend(files)
    artifacts.extend(_artifact(path, "model") for path in (model, vgf))
    return {
        "model": str(model),
        "vgf": str(vgf),
        "tosa_operators": operators,
        "segments": records,
        "skipped_compute_segments": segments.skipped_compute_segments,
    }, list({item["path"]: item for item in artifacts}.values())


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
        if "compatibility" in categories:
            model = prepare_tosa_model(local, output)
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
                str(model),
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


def _collect_segment(
    segment: Any, output: Path, payload: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run GCPE on one supported VGF segment and collect its databases and instructions."""
    import vgfpy
    from mlia.backend.nx_performance_estimator.vgf import (
        _for_each_vgf_op,
        _validate_gcpe_compatible_vgf,
    )

    runtime = resources.files("mlia_runtime_assets")
    artifacts: dict[str, dict[str, Any]] = {}

    def declare(path: Path, kind: str) -> str:
        name = str(path)
        artifacts[name] = _artifact(path, kind)
        return name

    work = output / f"segment-{segment.segment_index}"
    work.mkdir()
    instructions = work / "instructions.bin"
    with instructions.open("wb") as stream:
        _for_each_vgf_op(segment.path, lambda _index, data: stream.write(data), vgfpy)
    _validate_gcpe_compatible_vgf(segment.path, vgfpy)
    command = [
        str(runtime / "tools/graph-compiler-performance-estimator"),
        "-i",
        str(segment.path),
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
    record = asdict(segment)
    record["path"] = declare(segment.path, "model")
    record["spirv"] = base64.b64encode(segment.spirv).decode("ascii")
    files = {
        "debug_database": "result_debug_database.dat",
        "performance_database": "result_performance_database.dat",
        "model_performance": "result_network_performance_summary.json",
    }
    record = {
        "metadata": record,
        "instructions": declare(instructions, "spirv-instructions"),
        "outputs": {
            kind: declare(work / filename, kind) for kind, filename in files.items()
        },
    }
    return record, list(artifacts.values())


def validate_runtime(request: dict[str, Any]) -> None:
    """Check the complete NX toolchain before publishing runtime readiness."""
    import importlib

    if request["operation"] != "nx/execute":
        raise ValueError(f"Unsupported NX operation: {request['operation']}")
    importlib.import_module("vgfpy")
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
