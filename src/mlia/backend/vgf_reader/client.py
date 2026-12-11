# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Read and validate VGF worker results."""

from pathlib import Path
from typing import Any

from mlia.core.errors import ConfigurationError
from mlia.runtime.session import invoke

from mlia.backend.nx_performance_estimator.results import _decode_segment
from mlia.backend.nx_performance_estimator.vgf import GCPEVGFSegments


def declared(result: dict[str, Any], value: str, kind: str) -> str:
    """Require a path to be declared by the worker that produced it."""
    if not any(a["path"] == value and a["kind"] == kind for a in result["artifacts"]):
        raise ConfigurationError(f"Undeclared {kind} artifact: {value}")
    return value


def read_segments(model: Path, purpose: str) -> dict[str, Any]:
    """Request segment data and verify paths before passing them to another worker."""
    result = invoke("vgf/read", {"model": str(model.resolve()), "purpose": purpose})
    payload = result["payload"]
    declared(result, payload["vgf"], "model")
    for record in payload["segments"]:
        declared(result, record["metadata"]["path"], "model")
        if purpose == "execution":
            declared(result, record["instructions"], "spirv-instructions")
    return result


def profiling_segments(model: Path) -> GCPEVGFSegments:
    """Restore metadata and SPIR-V bytes for measured capture matching."""
    payload = read_segments(model, "profiling")["payload"]
    return GCPEVGFSegments(
        [
            _decode_segment(r["metadata"], Path(r["metadata"]["path"]))
            for r in payload["segments"]
        ],
        payload["skipped_compute_segments"],
    )
