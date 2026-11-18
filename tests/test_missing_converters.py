# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Tests for missing converter plugins."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from mlia.target.neural_technology.conversion import (
    build_front_end_transform_request,
    transform_front_end_model,
)

from mlia.core.errors import ConfigurationError
from mlia.transformers.error import TransformerNotFoundError
from mlia.transformers.registry import TransformRequest


def test_build_front_end_transform_request_passes_disable_quantization_for_pt2_to_tosa(
    tmp_path: Path,
) -> None:
    request = build_front_end_transform_request(
        tmp_path / "model.pt2",
        tmp_path,
        enable_quantization=False,
    )

    assert request == TransformRequest(
        model=tmp_path / "model.pt2",
        output_dir=tmp_path,
        target_format="tosa",
        transform_options={"enable_quantization": False},
    )


def test_build_front_end_transform_request_passes_enable_quantization_for_pt2_to_tosa(
    tmp_path: Path,
) -> None:
    request = build_front_end_transform_request(
        tmp_path / "model.pt2",
        tmp_path,
        enable_quantization=True,
    )

    assert request == TransformRequest(
        model=tmp_path / "model.pt2",
        output_dir=tmp_path,
        target_format="tosa",
        transform_options={"enable_quantization": True},
    )


def test_pt2_transform_request_omits_unset_quantization(
    tmp_path: Path,
) -> None:
    request = build_front_end_transform_request(
        tmp_path / "model.pt2",
        tmp_path,
        enable_quantization=None,
    )

    assert request == TransformRequest(
        model=tmp_path / "model.pt2",
        output_dir=tmp_path,
        target_format="tosa",
        transform_options={},
    )


def test_build_front_end_transform_request_forwards_tflite_output_options(
    tmp_path: Path,
) -> None:
    request = build_front_end_transform_request(
        tmp_path / "model.tflite",
        tmp_path,
        output_format="mlir-bytecode",
        emit_debug_info=True,
    )

    assert request == TransformRequest(
        tmp_path / "model.tflite",
        tmp_path,
        "tosa",
        {"output_format": "mlir-bytecode", "emit_debug_info": True},
    )


def test_transform_front_end_model_dispatches_transform_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_path = tmp_path / "converted.tosa"
    captured: dict[str, Any] = {}

    def fake_transform_model(_logger: object, request: TransformRequest) -> Path:
        captured["request"] = request
        return expected_path

    monkeypatch.setattr(
        "mlia.target.neural_technology.conversion.transform_model_with_notice",
        fake_transform_model,
    )

    result = transform_front_end_model(
        tmp_path / "model.pt2",
        tmp_path,
        enable_quantization=False,
    )

    assert result == expected_path
    assert captured["request"] == TransformRequest(
        model=tmp_path / "model.pt2",
        output_dir=tmp_path,
        target_format="tosa",
        transform_options={"enable_quantization": False},
    )


def test_transform_front_end_model_rejects_missing_pt2_transformer_for_no_ptq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "mlia.target.neural_technology.conversion.transform_model_with_notice",
        MagicMock(side_effect=TransformerNotFoundError("missing")),
    )

    with pytest.raises(ConfigurationError, match="converter from .pt2 to tosa"):
        transform_front_end_model(
            tmp_path / "model.pt2",
            tmp_path,
            enable_quantization=False,
        )


def test_transform_front_end_model_ignores_unsupported_flag_for_non_pt2_transform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_path = tmp_path / "legacy.tosa"
    captured: dict[str, Any] = {}

    def fake_transform_model(_logger: object, request: TransformRequest) -> Path:
        captured["request"] = request
        return expected_path

    monkeypatch.setattr(
        "mlia.target.neural_technology.conversion.transform_model_with_notice",
        fake_transform_model,
    )

    result = transform_front_end_model(
        tmp_path / "model.tflite",
        tmp_path,
        enable_quantization=False,
    )

    assert result == expected_path
    assert captured["request"] == TransformRequest(
        model=tmp_path / "model.tflite",
        output_dir=tmp_path,
        target_format="tosa",
        transform_options={},
    )


def test_converter_output_must_be_accepted_by_nx(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "mlia.target.neural_technology.conversion.transform_model_with_notice",
        lambda logger, request: tmp_path / "unexpected.pte",
    )
    with pytest.raises(ConfigurationError, match="NX requires TOSA or VGF"):
        transform_front_end_model(tmp_path / "model.pt2", tmp_path)
