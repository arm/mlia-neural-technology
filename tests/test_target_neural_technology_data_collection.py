# SPDX-FileCopyrightText: Copyright 2023-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Target analyzers consume shared runtime evidence without executing native tools."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from mlia.core.common import AdviceCategory
from mlia.core.context import ExecutionContext
from mlia.core.errors import ConfigurationError

from mlia.target.neural_technology.config import NeuralTechnologyConfiguration
from mlia.target.neural_technology import data_collection as collectors
from mlia.target.neural_technology.execution import NXRuntimeCollection
from mlia.target.neural_technology.conversion import get_front_end_output_subdir


@pytest.mark.parametrize(
    "suffix,subdir",
    [
        (".tflite", "tflite-to-tosa"),
        (".pt2", "pt2-to-tosa"),
        (".pte", "pte-to-delegate"),
        (".tosa", None),
    ],
)
def test_conversion_directory(tmp_path, suffix, subdir):
    """Conversion directories retain their public names."""
    assert get_front_end_output_subdir(tmp_path / ("model" + suffix)) == subdir


@pytest.mark.parametrize("suffix", [".tflite", ".pt2", ".pte", ".tosa", ".vgf", ".h5"])
@pytest.mark.parametrize("performance", [False, True])
def test_collectors_analyze_runtime_evidence(
    monkeypatch, tmp_path, suffix, performance
):
    """Keep original-model attribution and profile metadata in frontend results."""
    model = tmp_path / ("model" + suffix)
    model.touch()
    cfg = NeuralTechnologyConfiguration(
        target="neural-technology", profile_name="custom"
    )
    collected = SimpleNamespace(model=tmp_path / "converted.tosa")
    collection = Mock()
    collection.collect.return_value = collected
    evidence = Mock()
    evidence.to_standardized_output.return_value = {"results": []}
    analyzer = Mock()
    analyzer.estimate.return_value = evidence
    analyzer.check_compatibility.return_value = evidence
    factory = Mock(return_value=analyzer)
    cls = (
        collectors.NeuralTechnologyPerformance
        if performance
        else collectors.NeuralTechnologyCompatibility
    )
    monkeypatch.setattr(
        collectors,
        "NXPerformanceEstimatorPerformanceEstimator"
        if performance
        else "NXCompatibilityChecker",
        factory,
    )
    args = [model, cfg, "nx-performance-estimator"] if performance else [model, cfg]
    collector = cls(*args, runtime_collection=collection)
    collector.set_context(ExecutionContext(output_dir=tmp_path))
    if suffix == ".h5":
        with pytest.raises(ConfigurationError, match="Input must be"):
            collector.collect_data()
        collection.collect.assert_not_called()
        return
    result = collector.collect_data()
    assert result.legacy_info is evidence
    assert result.standardized_output == {"results": []}
    collection.collect.assert_called_once_with(collector.context.output_dir)
    assert factory.call_args.kwargs["collection"] is collected
    options = evidence.to_standardized_output.call_args.kwargs
    assert options["model_path"] == model
    assert options["target_config"]["profile_name"] == "custom"
    if not performance:
        assert options["source_operator_attribution_available"] is (suffix != ".tflite")
        assert bool(options["warnings"]) is (suffix == ".tflite")


@pytest.mark.parametrize(
    "suffix,converted",
    [(".tflite", True), (".pt2", True), (".pte", True), (".vgf", False)],
)
def test_collection_converts_and_executes_only_once(
    monkeypatch, tmp_path, suffix, converted
):
    """Compatibility and performance share the selected complete toolchain result."""
    from mlia.backend.nx_performance_estimator.results import NXCollectedData

    model = tmp_path / ("model" + suffix)
    transformed = tmp_path / ("converted.vgf" if suffix == ".pte" else "converted.tosa")
    converter = Mock(return_value=transformed)
    monkeypatch.setattr(
        "mlia.target.neural_technology.conversion.transform_front_end_model",
        converter,
    )
    invoke = Mock(return_value={"payload": {}, "artifacts": []})
    monkeypatch.setattr("mlia.runtime.session.invoke", invoke)
    collected = SimpleNamespace(tosa_ops={})
    monkeypatch.setattr(NXCollectedData, "from_result", Mock(return_value=collected))
    collection = NXRuntimeCollection(
        model,
        {"nx-performance-estimator": {}},
        {AdviceCategory.COMPATIBILITY, AdviceCategory.PERFORMANCE},
    )
    assert collection.collect(tmp_path) is collected
    assert collection.collect(tmp_path) is collected
    assert converter.call_count == int(converted)
    invoke.assert_called_once()
    operation, payload = invoke.call_args.args
    assert operation == "nx/execute"
    assert payload["categories"] == ["compatibility", "performance"]
    assert payload["model"] == str((transformed if converted else model).resolve())
    if converted:
        expected_dir = {
            ".tflite": "tflite-to-tosa",
            ".pt2": "pt2-to-tosa",
            ".pte": "pte-to-delegate",
        }[suffix]
        assert converter.call_args.args[1] == tmp_path / expected_dir
    if suffix == ".tflite":
        assert converter.call_args.kwargs["enable_quantization"] is True
        assert converter.call_args.kwargs["emit_debug_info"] is True


def test_compatibility_only_collection_omits_dram_settings(monkeypatch, tmp_path):
    """Compatibility analysis can use a profile without DRAM advice settings."""
    from mlia.backend.nx_performance_estimator.results import NXCollectedData

    transformed = tmp_path / "converted.tosa"
    converter = Mock(return_value=transformed)
    monkeypatch.setattr(
        "mlia.target.neural_technology.conversion.transform_front_end_model",
        converter,
    )
    invoke = Mock(return_value={"payload": {}, "artifacts": []})
    monkeypatch.setattr("mlia.runtime.session.invoke", invoke)
    collected = SimpleNamespace(tosa_ops={})
    monkeypatch.setattr(NXCollectedData, "from_result", Mock(return_value=collected))
    collection = NXRuntimeCollection(
        tmp_path / "model.tflite", {}, {AdviceCategory.COMPATIBILITY}
    )

    assert collection.collect(tmp_path) is collected
    converter.assert_called_once()
    invoke.assert_called_once()
    assert invoke.call_args.args[1]["categories"] == ["compatibility"]


@pytest.mark.parametrize(
    "categories",
    [
        {AdviceCategory.PERFORMANCE},
        {AdviceCategory.COMPATIBILITY, AdviceCategory.PERFORMANCE},
    ],
)
def test_collection_runs_without_dram_options(monkeypatch, tmp_path, categories):
    """Performance analysis can convert and execute with existing profiles."""
    from mlia.backend.nx_performance_estimator.results import NXCollectedData

    transformed = tmp_path / "converted.tosa"
    converter = Mock(return_value=transformed)
    invoke = Mock(return_value={"payload": {}, "artifacts": []})
    monkeypatch.setattr(
        "mlia.target.neural_technology.conversion.transform_front_end_model",
        converter,
    )
    monkeypatch.setattr("mlia.runtime.session.invoke", invoke)
    collected = SimpleNamespace(tosa_ops={})
    monkeypatch.setattr(NXCollectedData, "from_result", Mock(return_value=collected))
    collection = NXRuntimeCollection(
        tmp_path / "model.tflite",
        {},
        categories,
    )
    assert collection.collect(tmp_path) is collected
    converter.assert_called_once()
    invoke.assert_called_once()


def test_incomplete_operator_evidence_rejected(monkeypatch, tmp_path):
    """Compatibility cannot silently lose TOSA operator evidence."""
    from mlia.backend.nx_performance_estimator.results import NXCollectedData

    monkeypatch.setattr("mlia.runtime.session.invoke", Mock(return_value={}))
    monkeypatch.setattr(
        NXCollectedData,
        "from_result",
        Mock(return_value=SimpleNamespace(tosa_ops=None)),
    )
    collection = NXRuntimeCollection(
        tmp_path / "model.tosa",
        {"nx-performance-estimator": {}},
        {AdviceCategory.COMPATIBILITY},
    )
    with pytest.raises(ConfigurationError, match="omitted TOSA operator facts"):
        collection.collect(tmp_path)
