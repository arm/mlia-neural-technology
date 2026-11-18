# SPDX-FileCopyrightText: Copyright 2023-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Request NX-compatible model files from the profile-selected converter."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from mlia.nx_utils.boundaries.process import (
    transform_model_with_notice,
)
from mlia.nx_utils.filesystem import (
    is_pte_file,
    is_pytorch_file,
    is_tosa_file,
)

from mlia.core.errors import ConfigurationError
from mlia.transformers.error import TransformerNotFoundError
from mlia.transformers.registry import TransformRequest

logger = logging.getLogger(__name__)


def _is_tflite_file(model: Path) -> bool:
    return model.suffix == ".tflite"


def get_front_end_output_subdir(model_file: Path) -> str | None:
    """Return the standard output subdir for a converted frontend model."""
    if _is_tflite_file(model_file):
        return "tflite-to-tosa"
    if is_pytorch_file(model_file):
        return "pt2-to-tosa"
    if is_pte_file(model_file):
        return "pte-to-delegate"
    return None


def build_front_end_transform_request(
    model_file: Path,
    output_dir: Path,
    *,
    enable_quantization: bool | None = None,
    output_format: str | None = None,
    emit_debug_info: bool | None = None,
) -> TransformRequest:
    """Build the transformer request for a supported frontend model."""
    if not any(
        [
            _is_tflite_file(model_file),
            is_pytorch_file(model_file),
            is_pte_file(model_file),
        ]
    ):
        raise ConfigurationError("Input must be a TFLite, PyTorch or PTE file.")

    target_format = "delegate" if is_pte_file(model_file) else "tosa"
    transform_options: dict[str, Any] = {}
    if is_pytorch_file(model_file) and enable_quantization is not None:
        transform_options["enable_quantization"] = enable_quantization
    if output_format is not None:
        transform_options["output_format"] = output_format
    if emit_debug_info is not None:
        transform_options["emit_debug_info"] = emit_debug_info

    return TransformRequest(
        model=model_file,
        output_dir=output_dir,
        target_format=target_format,
        transform_options=transform_options,
    )


def transform_front_end_model(
    model_file: Path,
    output_dir: Path,
    *,
    enable_quantization: bool | None = None,
    output_format: str | None = None,
    emit_debug_info: bool | None = None,
) -> Path:
    """Convert a supported frontend input to TOSA/VGF or pass through TOSA."""
    if is_tosa_file(model_file):
        return model_file

    request = build_front_end_transform_request(
        model_file,
        output_dir,
        enable_quantization=enable_quantization,
        output_format=output_format,
        emit_debug_info=emit_debug_info,
    )
    try:
        converted = transform_model_with_notice(logger, request)
    except TransformerNotFoundError as err:
        raise ConfigurationError(
            f"No converter from {model_file.suffix} to {request.target_format} "
            "supports the requested options. Install a compatible converter plugin."
        ) from err
    if converted.suffix.lower() not in {".tosa", ".tosamlir", ".mlirbc", ".vgf"}:
        raise ConfigurationError(
            f"Selected converter produced {converted.suffix}; NX requires TOSA or VGF."
        )
    return converted
