# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Decode NX worker artifacts into inputs for compatibility and performance analysis."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlia.backend.ml_sdk_model_converter.tosa_reader import TosaOp, TosaOpType
from mlia.backend.nx_performance_estimator.debug_info import SpirvDebugNameMap
from mlia.backend.nx_performance_estimator.vgf import GCPEVGFSegment, GCPEVGFSegments
from mlia.core.errors import ConfigurationError


@dataclass
class NXPerformanceEstimatorOutputFiles:
    """Collection of output files of the NX Performance Estimator."""

    debug_database: Path
    performance_database: Path
    model_performance: Path


@dataclass
class NXCollectedData:
    """Validated raw inputs shared by frontend compatibility and performance analysis."""

    model: Path
    vgf: Path
    segments: GCPEVGFSegments
    tosa_ops: dict[int, TosaOp] | None
    outputs: dict[Path, NXPerformanceEstimatorOutputFiles]
    instructions: dict[Path, Path]

    @classmethod
    def from_result(cls, result: dict[str, Any]) -> NXCollectedData:
        """Require every referenced file to be a declared runtime artifact."""
        artifacts = {item["path"]: item for item in result["artifacts"]}

        def artifact(value: str, kind: str) -> Path:
            if value not in artifacts or artifacts[value]["kind"] != kind:
                raise ValueError(f"Undeclared {kind} artifact: {value}")
            return Path(value)

        try:
            payload = result["payload"]
            model = artifact(payload["model"], "model")
            vgf = artifact(payload["vgf"], "model")
            segments, outputs, instructions = [], {}, {}
            indexes = set()
            for record in payload["segments"]:
                metadata = record["metadata"]
                path = artifact(metadata["path"], "model")
                segment = _decode_segment(metadata, path)
                if path in outputs or segment.segment_index in indexes:
                    raise ValueError("Duplicate collected VGF segment")
                indexes.add(segment.segment_index)
                segments.append(segment)
                outputs[path] = NXPerformanceEstimatorOutputFiles(
                    **{
                        key: artifact(record["outputs"][key], key)
                        for key in (
                            "debug_database",
                            "performance_database",
                            "model_performance",
                        )
                    }
                )
                instructions[path] = artifact(
                    record["instructions"], "spirv-instructions"
                )
            if not segments:
                raise ValueError("NX runtime returned no graph segments")
            return cls(
                model,
                vgf,
                GCPEVGFSegments(segments, payload["skipped_compute_segments"]),
                _decode_operators(payload["tosa_operators"]),
                outputs,
                instructions,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"Invalid NX runtime collection: {exc}") from exc


def _decode_segment(metadata: dict[str, Any], path: Path) -> GCPEVGFSegment:
    """Restore a segment's binary SPIR-V and source-name metadata from JSON."""
    return GCPEVGFSegment(
        **{
            **metadata,
            "path": path,
            "spirv": base64.b64decode(metadata["spirv"], validate=True),
            "debug_names": SpirvDebugNameMap(**metadata["debug_names"]),
        }
    )


def _decode_operators(operators: Any) -> dict[int, TosaOp] | None:
    """Restore TOSA operator identities when compatibility facts were requested."""
    if operators is None:
        return None
    if not isinstance(operators, dict):
        raise ValueError("TOSA operators must be an object")
    return {
        int(key): TosaOp(
            value["name"],
            value["loc"],
            TosaOpType[value["type"]] if value["type"] else None,
        )
        for key, value in operators.items()
    }
