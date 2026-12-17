# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Validate execution profiles and share one NX execution between analyzers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlia.core.common import AdviceCategory
from mlia.core.errors import ConfigurationError
from mlia.runtime.catalog import ExecutionProfile, selected_backends
from mlia.runtime.transformer import select_runtime_transformer

from mlia.target.neural_technology.conversion import build_front_end_transform_request

if TYPE_CHECKING:
    from mlia.target.config import TargetProfile

    from mlia.backend.nx_performance_estimator.results import NXCollectedData


def validate_execution_profile(
    profile: ExecutionProfile,
    model: str | Path | None,
    categories: set[AdviceCategory],
    target_config: TargetProfile | None = None,
) -> None:
    """Reject missing stages and unsupported schemas before installing packages."""
    if model is None:
        raise ConfigurationError("Neural Technology runtime execution requires a model")
    suffix = Path(model).suffix.lower()
    if selected_backends(profile.data) == ["neural-technology-profiling-data"]:
        if suffix not in {".etrecord", ".bin", ".vgf"} or categories != {
            AdviceCategory.PERFORMANCE
        }:
            raise ConfigurationError(
                "Measured profiling requires a VGF or ETRecord and performance analysis"
            )
        required = {"vgf/read": "vgf-segments/1"}
        if suffix != ".vgf":
            required["pytorch/read-artifacts"] = "executorch-artifacts/1"
    else:
        if suffix not in {
            ".tflite",
            ".pt2",
            ".pte",
            ".tosa",
            ".tosamlir",
            ".mlirbc",
            ".vgf",
        }:
            raise ConfigurationError(
                f"No isolated Neural Technology execution path for {suffix}"
            )
        required = {"nx/execute": "nx/2"}
        if suffix in {".tflite", ".pt2", ".pte"}:
            options = (
                target_config.backend_config.get("nx-performance-estimator", {})
                if target_config
                else {}
            )
            request = build_front_end_transform_request(
                Path(model),
                Path(model).parent,
                **_conversion_options(Path(model), options),
            )
            select_runtime_transformer(
                profile, request.model, request.target_format, request.transform_options
            )
    selected = {
        operation: definition.data["operations"][operation]["result_schema"]
        for operation, definition in profile.stages.values()
    }
    if selected.get("nx/execute") == "nx/3":
        required.update({"nx/execute": "nx/3", "vgf/read": "vgf-segments/1"})
        if suffix != ".vgf":
            required["nx/prepare"] = "nx-prepared/1"
    if "vgf/read" in selected:
        required["vgf/read"] = "vgf-segments/1"
    for operation, expected in required.items():
        if operation not in selected:
            raise ConfigurationError(
                f"Execution profile is missing required operation {operation}"
            )
        actual = selected[operation]
        if actual != expected:
            raise ConfigurationError(
                f"Selected runtime options are incompatible: {operation} "
                f"returns {actual}; expected {expected}"
            )


def _conversion_options(model: Path, options: dict[str, Any]) -> dict[str, Any]:
    """Use the same target-required conversion options in preflight and execution."""
    tflite = model.suffix.lower() == ".tflite"
    return {
        "enable_quantization": options.get("enable_quantization", True),
        "output_format": "mlir-text" if tflite else None,
        "emit_debug_info": True if tflite else None,
    }


class NXRuntimeCollection:
    """Collect once per analysis run and share raw outputs between target analyzers."""

    def __init__(
        self,
        model: Path,
        backend_config: dict[str, Any],
        categories: set[AdviceCategory],
    ) -> None:
        """Share one collection across the selected advice categories."""
        self.model = model
        self.backend_config = backend_config
        self.categories = categories
        self._result: NXCollectedData | None = None

    def collect(self, output_dir: Path) -> NXCollectedData:
        """Convert the input once, then execute the entire NX toolchain once."""
        from mlia.runtime.session import current_session, invoke

        from mlia.backend.nx_performance_estimator.config import (
            NXPerformanceEstimatorConfig,
            get_nx_resource_dir,
        )
        from mlia.backend.nx_performance_estimator.results import NXCollectedData
        from mlia.target.neural_technology.conversion import (
            get_front_end_output_subdir,
            transform_front_end_model,
        )

        if self._result is not None:
            return self._result
        options = self.backend_config.get("nx-performance-estimator", {})
        config = NXPerformanceEstimatorConfig(
            options.get("system_config") or "default",
            options.get("compiler_config") or "default",
        )
        config.set_config_dir(get_nx_resource_dir())
        compatibility = AdviceCategory.COMPATIBILITY in self.categories
        model = self.model
        if model.suffix.lower() in {".tflite", ".pt2", ".pte"}:
            model = transform_front_end_model(
                model,
                output_dir / (get_front_end_output_subdir(model) or ""),
                **_conversion_options(model, options),
            )
        payload = {
            "model": str(model.resolve()),
            "categories": sorted(category.name.lower() for category in self.categories),
            "system_config": str(config.system_config),
            "compiler_config": str(config.compiler_config),
        }
        session = current_session()
        execute_schema = (
            next(
                (
                    definition.data["operations"][operation]["result_schema"]
                    for operation, definition in session.profile.stages.values()
                    if operation == "nx/execute"
                ),
                None,
            )
            if session is not None
            else None
        )
        result = (
            _execute_with_reader(model, payload)
            if execute_schema == "nx/3"
            else invoke("nx/execute", payload)
        )
        collected = NXCollectedData.from_result(result)
        if (
            compatibility
            and model.suffix.lower() != ".vgf"
            and collected.tosa_ops is None
        ):
            raise ConfigurationError(
                "NX runtime omitted TOSA operator facts for compatibility"
            )
        self._result = collected
        return collected


def _execute_with_reader(model: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Join declared reader artifacts with the GCPE outputs in segment order."""
    from mlia.runtime.session import invoke

    from mlia.backend.vgf_reader.client import declared, read_segments

    artifacts = []
    operators = None
    prepared_model = None
    if model.suffix.lower() != ".vgf":
        prepared = invoke("nx/prepare", payload)
        prepared_model = declared(prepared, prepared["payload"]["model"], "model")
        vgf = Path(declared(prepared, prepared["payload"]["vgf"], "model"))
        operators = prepared["payload"]["tosa_operators"]
        artifacts.extend(prepared["artifacts"])
    else:
        vgf = model
    read = read_segments(vgf, "execution")
    segments = read["payload"]["segments"]
    if not segments:
        raise ConfigurationError("No VGF graph segments found for NX execution")
    estimated = invoke(
        "nx/execute",
        {
            "models": [s["metadata"]["path"] for s in segments],
            "compiler_config": payload["compiler_config"],
            "system_config": payload["system_config"],
        },
    )
    records = []
    for segment, outputs in zip(segments, estimated["payload"]["outputs"], strict=True):
        for kind in ("debug_database", "performance_database", "model_performance"):
            declared(estimated, outputs[kind], kind)
        records.append({**segment, "outputs": outputs})
    return {
        "payload": {
            **read["payload"],
            "model": prepared_model or read["payload"]["vgf"],
            "tosa_operators": operators,
            "segments": records,
        },
        "artifacts": artifacts + read["artifacts"] + estimated["artifacts"],
    }
