# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""The target selects toolchains without exposing internal NX preparation steps."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from mlia.core.common import AdviceCategory
from mlia.core.errors import ConfigurationError
from mlia.runtime.transformer import RuntimeTransformer
from mlia.utils.registry import Registry

from mlia.target.neural_technology.execution import validate_execution_profile


def profile_for(operations):
    return SimpleNamespace(
        data={"id": "test/nx", "stages": {op: {} for op in operations}},
        stages={
            op: (
                op,
                SimpleNamespace(data={"operations": {op: {"result_schema": schema}}}),
            )
            for op, schema in operations.items()
        },
    )


class TosaConverter:
    """Declare an alternative provider without executing backend code."""

    def supports(self, model, target_format, transform_options):
        return model.suffix in {".tflite", ".pt2"} and target_format == "tosa"

    def __call__(self, model, output_dir, **kwargs):
        pytest.fail("Profile validation must not execute conversion")


@pytest.fixture(autouse=True)
def converters(monkeypatch):
    registry = Registry()
    registry.register(
        "alternative", RuntimeTransformer(TosaConverter(), "other/to-tosa")
    )
    registry.register("second", RuntimeTransformer(TosaConverter(), "second/to-tosa"))
    monkeypatch.setattr("mlia.transformers.registry.transformer_registry", registry)


def test_missing_conversion_rejected_before_execution():
    with pytest.raises(ConfigurationError, match="converter.*tosa"):
        validate_execution_profile(
            profile_for({"nx/execute": "nx/2"}),
            Path("model.tflite"),
            {AdviceCategory.PERFORMANCE},
        )


def test_incompatible_result_contract_rejected():
    with pytest.raises(ConfigurationError, match="incompatible.*nx/99"):
        validate_execution_profile(
            profile_for({"nx/execute": "nx/99"}),
            Path("model.vgf"),
            {AdviceCategory.PERFORMANCE},
        )


@pytest.mark.parametrize(
    "suffix,operations",
    [
        ("vgf", {"nx/execute": "nx/2"}),
        ("tflite", {"other/to-tosa": "model/1", "nx/execute": "nx/2"}),
        ("pt2", {"other/to-tosa": "model/1", "nx/execute": "nx/2"}),
    ],
)
def test_one_nx_operation_supports_both_analyses(suffix, operations):
    validate_execution_profile(
        profile_for(operations),
        Path(f"model.{suffix}"),
        {AdviceCategory.COMPATIBILITY, AdviceCategory.PERFORMANCE},
    )


def test_granular_profile_requires_migration():
    with pytest.raises(ConfigurationError, match="nx/execute"):
        validate_execution_profile(
            profile_for({"nx/estimate": "nx/1"}),
            Path("model.vgf"),
            {AdviceCategory.PERFORMANCE},
        )


def test_converter_contract_is_checked_before_execution():
    with pytest.raises(ConfigurationError, match="model/99.*model/1"):
        validate_execution_profile(
            profile_for({"other/to-tosa": "model/99", "nx/execute": "nx/2"}),
            Path("model.pt2"),
            {AdviceCategory.PERFORMANCE},
        )


@pytest.mark.parametrize(
    "model,operations,message",
    [
        ("model.pte", {"other/to-tosa": "model/1"}, "converter.*delegate"),
        (
            "model.pt2",
            {"other/to-tosa": "model/1", "second/to-tosa": "model/1"},
            "multiple converters",
        ),
    ],
)
def test_incompatible_or_ambiguous_conversion_rejected(model, operations, message):
    with pytest.raises(ConfigurationError, match=message):
        validate_execution_profile(
            profile_for({"nx/execute": "nx/2", **operations}),
            Path(model),
            {AdviceCategory.PERFORMANCE},
        )


def collected_result(tmp_path):
    """A minimal raw worker result, with no analyzed metrics or advice."""
    model = str(tmp_path / "model.vgf")
    result = {
        "payload": {
            "model": model,
            "vgf": model,
            "tosa_operators": None,
            "skipped_compute_segments": [],
            "segments": [
                {
                    "metadata": {
                        "segment_index": 0,
                        "segment_name": "graph",
                        "path": model,
                        "debug_names": {},
                        "structural_source_operator_ids": [],
                        "spirv": "",
                    },
                    "instructions": str(tmp_path / "instructions.bin"),
                    "outputs": {
                        key: str(tmp_path / key)
                        for key in (
                            "debug_database",
                            "performance_database",
                            "model_performance",
                        )
                    },
                }
            ],
        },
        "artifacts": [{"path": model, "kind": "model"}],
    }
    result["artifacts"].append(
        {"path": str(tmp_path / "instructions.bin"), "kind": "spirv-instructions"}
    )
    result["artifacts"].extend(
        {"path": path, "kind": key}
        for key, path in result["payload"]["segments"][0]["outputs"].items()
    )
    return result


@pytest.mark.parametrize(
    "categories",
    [
        {AdviceCategory.COMPATIBILITY},
        {AdviceCategory.PERFORMANCE},
        {AdviceCategory.COMPATIBILITY, AdviceCategory.PERFORMANCE},
    ],
)
def test_analyzers_share_consistent_conversion(tmp_path, monkeypatch, categories):
    """One model conversion and one NX invocation supply both analysis categories."""
    from unittest.mock import Mock

    from mlia.target.neural_technology.execution import NXRuntimeCollection

    converter = Mock(return_value=tmp_path / "converted.vgf")
    invoke = Mock(return_value=collected_result(tmp_path))
    monkeypatch.setattr(
        "mlia.target.neural_technology.conversion.transform_front_end_model",
        converter,
    )
    monkeypatch.setattr("mlia.runtime.session.invoke", invoke)
    monkeypatch.setattr(
        "mlia.runtime.session.current_session",
        lambda: SimpleNamespace(profile=profile_for({"nx/execute": "nx/2"})),
    )
    collection = NXRuntimeCollection(
        tmp_path / "model.pt2",
        {"nx-performance-estimator": {}},
        categories,
    )
    first = collection.collect(tmp_path)
    assert collection.collect(tmp_path) is first
    assert converter.call_count == 1
    assert converter.call_args.kwargs["enable_quantization"] is True
    assert invoke.call_count == 1
    operation, request = invoke.call_args.args
    assert operation == "nx/execute"
    assert request["categories"] == sorted(
        category.name.lower() for category in categories
    )


def test_split_runtime_collection_executes_reader_segments(tmp_path, monkeypatch):
    """An nx/3 profile sends VGF segment models to the selected executor."""
    from unittest.mock import Mock

    from mlia.target.neural_technology.execution import NXRuntimeCollection

    read = collected_result(tmp_path)
    output_artifacts = read["artifacts"][2:]
    read["artifacts"] = read["artifacts"][:2]
    outputs = read["payload"]["segments"][0]["outputs"]
    read_segments = Mock(return_value=read)
    invoke = Mock(
        return_value={
            "payload": {"outputs": [outputs]},
            "artifacts": output_artifacts,
        }
    )
    monkeypatch.setattr(
        "mlia.runtime.session.current_session",
        lambda: SimpleNamespace(
            profile=profile_for({"nx/execute": "nx/3", "vgf/read": "vgf-segments/1"})
        ),
    )
    monkeypatch.setattr("mlia.runtime.session.invoke", invoke)
    monkeypatch.setattr("mlia.backend.vgf_reader.client.read_segments", read_segments)
    model = tmp_path / "model.vgf"
    collection = NXRuntimeCollection(
        model, {"nx-performance-estimator": {}}, {AdviceCategory.PERFORMANCE}
    )

    collected = collection.collect(tmp_path)

    assert collected.vgf == model
    read_segments.assert_called_once_with(model, "execution")
    invoke.assert_called_once_with(
        "nx/execute",
        {
            "models": [str(model)],
            "compiler_config": "default",
            "system_config": "default",
        },
    )


def test_split_runtime_collection_prepares_converted_model(tmp_path, monkeypatch):
    """An nx/3 profile prepares non-VGF input before reading its segments."""
    from unittest.mock import Mock, call

    from mlia.target.neural_technology.execution import NXRuntimeCollection

    model = tmp_path / "model.pt2"
    converted = tmp_path / "converted.tosa"
    vgf = tmp_path / "model.vgf"
    read = collected_result(tmp_path)
    output_artifacts = read["artifacts"][2:]
    read["artifacts"] = read["artifacts"][:2]
    outputs = read["payload"]["segments"][0]["outputs"]
    prepared = {
        "payload": {
            "model": str(model),
            "vgf": str(vgf),
            "tosa_operators": {},
        },
        "artifacts": [
            {"path": str(model), "kind": "model"},
            {"path": str(vgf), "kind": "model"},
        ],
    }
    read_segments = Mock(return_value=read)
    invoke = Mock(
        side_effect=[
            prepared,
            {"payload": {"outputs": [outputs]}, "artifacts": output_artifacts},
        ]
    )
    monkeypatch.setattr(
        "mlia.runtime.session.current_session",
        lambda: SimpleNamespace(
            profile=profile_for(
                {
                    "nx/prepare": "nx-prepared/1",
                    "nx/execute": "nx/3",
                    "vgf/read": "vgf-segments/1",
                }
            )
        ),
    )
    monkeypatch.setattr("mlia.runtime.session.invoke", invoke)
    monkeypatch.setattr("mlia.backend.vgf_reader.client.read_segments", read_segments)
    monkeypatch.setattr(
        "mlia.target.neural_technology.conversion.transform_front_end_model",
        Mock(return_value=converted),
    )
    collection = NXRuntimeCollection(
        model, {"nx-performance-estimator": {}}, {AdviceCategory.PERFORMANCE}
    )

    collected = collection.collect(tmp_path)

    assert collected.model == model
    read_segments.assert_called_once_with(vgf, "execution")
    assert invoke.call_args_list == [
        call(
            "nx/prepare",
            {
                "model": str(converted),
                "categories": ["performance"],
                "system_config": "default",
                "compiler_config": "default",
            },
        ),
        call(
            "nx/execute",
            {
                "models": [str(vgf)],
                "compiler_config": "default",
                "system_config": "default",
            },
        ),
    ]


def test_collection_rejects_undeclared_output(tmp_path):
    """Nested raw-output references must belong to the validated artifact list."""
    from mlia.backend.nx_performance_estimator.results import NXCollectedData

    result = collected_result(tmp_path)
    result["payload"]["segments"][0]["outputs"]["debug_database"] = "/outside.dat"
    with pytest.raises(ConfigurationError, match="Undeclared debug_database"):
        NXCollectedData.from_result(result)


@pytest.mark.parametrize("operators", [[], "invalid"])
def test_collection_rejects_malformed_operator_facts(tmp_path, operators):
    """Malformed worker facts report a configuration error before analysis."""
    from mlia.backend.nx_performance_estimator.results import NXCollectedData

    result = collected_result(tmp_path)
    result["payload"]["tosa_operators"] = operators
    with pytest.raises(ConfigurationError, match="TOSA operators must be an object"):
        NXCollectedData.from_result(result)


@pytest.mark.parametrize(
    "model,category,backend_options,expected",
    [
        (
            "model.tflite",
            AdviceCategory.PERFORMANCE,
            {},
            {"output_format": "mlir-text", "emit_debug_info": True},
        ),
        ("model.pt2", AdviceCategory.COMPATIBILITY, {}, {"enable_quantization": True}),
        (
            "model.pt2",
            AdviceCategory.COMPATIBILITY,
            {"enable_quantization": False},
            {"enable_quantization": False},
        ),
    ],
)
def test_validation_uses_execution_options(
    model, category, backend_options, expected, monkeypatch
):
    """Preflight considers fixed conversion options and resolved user overrides."""

    class Converter(TosaConverter):
        def supports(self, model, target_format, transform_options):
            assert transform_options == expected
            return super().supports(model, target_format, transform_options)

    registry = Registry()
    registry.register("alternative", RuntimeTransformer(Converter(), "other/to-tosa"))
    monkeypatch.setattr("mlia.transformers.registry.transformer_registry", registry)
    validate_execution_profile(
        profile_for({"other/to-tosa": "model/1", "nx/execute": "nx/2"}),
        Path(model),
        {category},
        SimpleNamespace(backend_config={"nx-performance-estimator": backend_options}),
    )


def test_split_runtime_requires_reader():
    with pytest.raises(ConfigurationError, match="vgf/read"):
        validate_execution_profile(
            profile_for({"nx/execute": "nx/3"}),
            Path("model.vgf"),
            {AdviceCategory.PERFORMANCE},
        )
    validate_execution_profile(
        profile_for({"nx/execute": "nx/3", "vgf/read": "vgf-segments/1"}),
        Path("model.vgf"),
        {AdviceCategory.PERFORMANCE},
    )


def test_reader_paths_are_verified_before_estimation(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from mlia.backend.vgf_reader.client import read_segments

    result = collected_result(tmp_path)
    result["payload"]["segments"][0]["metadata"]["path"] = "/undeclared.vgf"
    monkeypatch.setattr(
        "mlia.backend.vgf_reader.client.invoke", Mock(return_value=result)
    )
    with pytest.raises(ConfigurationError, match="Undeclared model artifact"):
        read_segments(tmp_path / "model.vgf", "execution")
