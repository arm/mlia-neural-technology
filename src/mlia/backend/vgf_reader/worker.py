# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Read VGF segments with the binding installed in this worker."""

import base64
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mlia.backend.nx_performance_estimator.debug_info import (
    read_spirv_debug_names_from_bytes,
)
from mlia.backend.nx_performance_estimator.vgf import (
    _decode_vgf,
    _for_each_vgf_op,
    _prepare_gcpe_compatible_vgfs,
    _segment_spirv,
    _validate_gcpe_compatible_vgf,
)


def validate_runtime(request: dict[str, Any]) -> None:
    """Verify the binding imports in this runtime before it is marked ready."""
    import vgfpy

    if not callable(vgfpy.CreateHeaderDecoder):
        raise ValueError("VGF reader is unavailable")


def run(request: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Decode a VGF for estimation, capture matching, or companion profiling."""
    import vgfpy

    payload = request["payload"]
    source = Path(payload["model"])
    if payload.get("purpose") == "operator-ids":
        decoded = _decode_vgf(memoryview(source.read_bytes()), vgfpy, source)
        operators = {
            str(i): read_spirv_debug_names_from_bytes(
                _segment_spirv(decoded, i)
            ).op_ext_inst_spirv_ids
            for i in range(decoded.sequence.modelSequenceTableSize())
            if decoded.sequence.getSegmentType(i) == vgfpy.ModuleType.Graph
        }
        return {"operators": operators}, []

    output = Path(request["output_dir"])
    model = output / source.name
    shutil.copyfile(source, model)
    segments = _prepare_gcpe_compatible_vgfs(model, output / "segments", vgfpy)
    artifacts = {
        str(model): {"kind": "model", "path": str(model), "representation": "vgf"}
    }
    records = []
    for segment in segments:
        path = str(segment.path)
        metadata = asdict(segment)
        metadata.update(
            path=path, spirv=base64.b64encode(segment.spirv).decode("ascii")
        )
        record: dict[str, Any] = {"metadata": metadata}
        artifacts[path] = {"kind": "model", "path": path, "representation": "vgf"}
        if payload.get("purpose") != "profiling":
            _validate_gcpe_compatible_vgf(segment.path, vgfpy)
            instructions = output / f"instructions-{segment.segment_index}.bin"
            with instructions.open("wb") as stream:
                _for_each_vgf_op(
                    segment.path, lambda _, data: stream.write(data), vgfpy
                )
            record["instructions"] = str(instructions)
            artifacts[str(instructions)] = {
                "kind": "spirv-instructions",
                "path": str(instructions),
            }
        records.append(record)
    return {
        "vgf": str(model),
        "segments": records,
        "skipped_compute_segments": segments.skipped_compute_segments,
    }, list(artifacts.values())
