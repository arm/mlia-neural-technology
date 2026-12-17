# SPDX-FileCopyrightText: Copyright 2023-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Neural Accelerator Performance Estimator performance estimation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import mlia.core.output_schema as schema
from mlia.backend.nx_performance_estimator.advice import (
    NXAdviceRecord,
    add_dram_traffic_advice,
)
from mlia.backend.nx_performance_estimator.config import (
    NXPerformanceEstimatorConfig,
)
from mlia.backend.nx_performance_estimator.performance import (
    NXModelPerformanceStats,
    NXPerformanceEstimatorPerformanceEstimator,
    NXPerformanceEstimatorPerformanceMetrics,
    NXSegmentPerformanceDatabase,
    NXSegmentPerformanceEntities,
    _performance_group_entity_id,
    build_performance_metrics_from_segment_databases,
)
from mlia.backend.nx_performance_estimator.results import NXCollectedData
from mlia.backend.nx_performance_estimator.vgf import GCPEVGFSegment, GCPEVGFSegments
from mlia.backend.nx_performance_estimator.debug_info import SpirvDebugNameMap
from mlia.backend.nx_performance_estimator.results import (
    NXPerformanceEstimatorOutputFiles,
)
from mlia.backend.nx_performance_estimator.statistics import (
    NXOperatorPerformanceStats,
)
from mlia.core.output_postprocessing import postprocess_standardized_output
from mlia.core.output_validation import validate_standardized_output
from mlia.core.settings import ApplicationSettings, FilteringSettings
from mlia.target.neural_technology.config import NeuralTechnologyConfiguration


def _collection(model: Path, segments: list[GCPEVGFSegment]) -> NXCollectedData:
    """Raw runtime outputs used by the performance analyzer."""
    return NXCollectedData(
        model=model,
        vgf=model,
        segments=GCPEVGFSegments(segments),
        tosa_ops=None,
        outputs={
            segment.path: NXPerformanceEstimatorOutputFiles(
                performance_database=segment.path.parent / "performance.dat",
                debug_database=segment.path.parent / "debug.dat",
                model_performance=segment.path.parent / "model.json",
            )
            for segment in segments
        },
        instructions={
            segment.path: segment.path.with_suffix(".instructions")
            for segment in segments
        },
    )


def test_parallel_advice_requires_complete_nx_region() -> None:
    """Report all branch operations only when every linked entity is NX placed."""
    metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=MagicMock(),
        performance_db_parser=None,
        chain_performance_metrics={},
        cascade_performance_metrics={},
        model_performance_stats=None,
        advice=[
            NXAdviceRecord(
                "advice/parallel",
                "performance",
                "info",
                "Parallel advice",
                affected_entity_ids=("source_operator/a", "source_operator/b"),
            ),
            NXAdviceRecord(
                "advice/single",
                "performance",
                "info",
                "Single advice",
                "source_operator/a",
            ),
        ],
    )
    nx_a = schema.Entity("source_operator/a", "source_operator", "A", "NX")
    nx_b = schema.Entity("source_operator/b", "source_operator", "B", "NX")
    ee_b = schema.Entity("source_operator/b", "source_operator", "B", "EE")

    assert [
        item.affected_entity_ids for item in metrics._build_result_advice([nx_a, nx_b])
    ] == [
        ["source_operator/a", "source_operator/b"],
        ["source_operator/a"],
    ]
    assert [item.id for item in metrics._build_result_advice([nx_a, ee_b])] == [
        "advice/single"
    ]


def test_parallel_advice_inherits_nx_placement_from_chain() -> None:
    """Source operators under an NX chain are eligible for graph advice."""
    metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=MagicMock(),
        performance_db_parser=None,
        chain_performance_metrics={},
        cascade_performance_metrics={},
        model_performance_stats=None,
        advice=[
            NXAdviceRecord(
                "advice/parallel",
                "performance",
                "info",
                "Parallel advice",
                affected_entity_ids=("source_operator/a", "source_operator/b"),
            )
        ],
    )
    entities = [
        schema.Entity("chain/nx", "chain", "NX chain", "NX", child_ids=["group/nx"]),
        schema.Entity(
            "group/nx",
            "performance_group",
            "Group",
            parent_ids=["chain/nx"],
            child_ids=["source_operator/a", "source_operator/b"],
        ),
        schema.Entity(
            "source_operator/a", "source_operator", "A", parent_ids=["group/nx"]
        ),
        schema.Entity(
            "source_operator/b", "source_operator", "B", parent_ids=["group/nx"]
        ),
    ]

    assert [item.id for item in metrics._build_result_advice(entities)] == [
        "advice/parallel"
    ]
    entities.extend(
        [
            schema.Entity("nn_module/model", "nn_module", "Model"),
            schema.Entity("code_stack/model", "code_stack", "model.py:1"),
        ]
    )
    entities[2] = replace(
        entities[2],
        parent_ids=["group/nx", "nn_module/model", "code_stack/model"],
    )
    assert [item.id for item in metrics._build_result_advice(entities)] == [
        "advice/parallel"
    ]
    entities[0] = replace(entities[0], placement="EE")
    assert metrics._build_result_advice(entities) == []
    entities[0] = replace(entities[0], placement="NX")
    metrics.segment_entities = [
        NXSegmentPerformanceEntities(
            0, "graph", [], [], ee_source_operator_ids=["source_operator/a"]
        )
    ]
    assert metrics._build_result_advice(entities) == []
    metrics.segment_entities = []
    entities[2] = replace(
        entities[2], parent_ids=["nn_module/model", "code_stack/model"]
    )
    assert metrics._build_result_advice(entities) == []


def test_parallel_advice_links_structural_join_only_with_nx_branches() -> None:
    """A structural join may be linked when the whole compute region is NX."""
    join_id = "source_operator/join"
    metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=MagicMock(),
        performance_db_parser=None,
        chain_performance_metrics={},
        cascade_performance_metrics={},
        model_performance_stats=None,
        segment_entities=[
            NXSegmentPerformanceEntities(
                0, "graph", [], [], structural_source_operator_ids=[join_id]
            )
        ],
        advice=[
            NXAdviceRecord(
                "advice/parallel",
                "performance",
                "info",
                "Parallel advice",
                affected_entity_ids=("source_operator/a", "source_operator/b", join_id),
                structural_join_entity_id=join_id,
            )
        ],
    )
    entities = [
        schema.Entity("chain/nx", "chain", "NX chain", "NX"),
        schema.Entity(
            "source_operator/a", "source_operator", "A", parent_ids=["chain/nx"]
        ),
        schema.Entity(
            "source_operator/b", "source_operator", "B", parent_ids=["chain/nx"]
        ),
        schema.Entity(join_id, "source_operator", "Concat", parent_ids=["segment/0"]),
        schema.Entity("segment/0", "segment", "Graph"),
    ]

    assert metrics._build_result_advice(entities)[0].affected_entity_ids == [
        "source_operator/a",
        "source_operator/b",
        join_id,
    ]
    entities[0] = replace(entities[0], placement="EE")
    assert metrics._build_result_advice(entities) == []
    entities[0] = replace(entities[0], placement="NX")
    metrics.segment_entities = []
    assert metrics._build_result_advice(entities) == []


@pytest.mark.parametrize(
    "shader_segment, shader_label, expected_advice",
    [
        (None, None, True),
        (0, "join", False),
        (0, "branch-a", False),
        (0, "fork", False),
        (0, "unrelated", True),
        (1, "branch-a", True),
    ],
)
def test_parallel_advice_uses_segment_shader_placement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shader_segment: int | None,
    shader_label: str | None,
    expected_advice: bool,
) -> None:
    """Shader placement vetoes only advice linked to its segment-local source."""

    class FakePerformanceStats:
        def __init__(self, *args: object, segment_index: int, **kwargs: object) -> None:
            self.segment_index = segment_index

        def process_stats_per_chain(self) -> dict[str, NXOperatorPerformanceStats]:
            return {
                "1": NXOperatorPerformanceStats(
                    op_id=["1"],
                    op_cycles=1,
                    total_cycles=1,
                    memory={},
                    utilization=[],
                    operators=[
                        {
                            "source_operator_ids": [
                                schema.vgf_source_operator_id(
                                    self.segment_index, source_id
                                )
                            ],
                            "operator_types": ["ADD"],
                        }
                        for source_id in (1, 2, 5)
                    ],
                )
            }

        def process_stats_per_cascade(self) -> dict[str, NXOperatorPerformanceStats]:
            return {}

    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance.NXPerformanceStats",
        FakePerformanceStats,
    )
    stats = NXModelPerformanceStats(
        compiled_size=1,
        cache_cycles=0,
        cache_read_bytes=0,
        cache_write_bytes=0,
        compute_cycles=1,
        dram_cycles=0,
        dram_read_bytes=0,
        dram_write_bytes=0,
        dram_footprint=0,
        inference_time=1.0,
        infs_per_sec=1.0,
        total_cycles=1,
    )
    debug_names = SpirvDebugNameMap(
        spirv_id_to_debug_name={
            "1": "branch-a",
            "2": "branch-b",
            "3": "join",
            "4": "unrelated",
            "5": "fork",
        },
        debug_name_to_spirv_ids={
            "branch-a": ["1"],
            "branch-b": ["2"],
            "join": ["3"],
            "unrelated": ["4"],
            "fork": ["5"],
        },
    )
    segment_databases = [
        NXSegmentPerformanceDatabase(
            segment_index=index,
            segment_name="graph",
            debug_database={
                "tosa_op_id_to_api_labels": {"1": ["branch-a", "branch-b"]},
                "shader_op_id_to_api_labels": (
                    {"2": [shader_label]}
                    if shader_segment == index and shader_label is not None
                    else {}
                ),
            },
            performance_database={},
            model_performance_stats=stats,
            debug_names=debug_names,
            structural_source_operator_ids=(
                [schema.vgf_source_operator_id(0, 3)] if index == 0 else []
            ),
        )
        for index in range(2 if shader_segment == 1 else 1)
    ]
    metrics = build_performance_metrics_from_segment_databases(
        backend_config=NXPerformanceEstimatorConfig("default", "default"),
        segment_databases=segment_databases,
    )
    affected_ids = tuple(
        schema.vgf_source_operator_id(0, index) for index in (5, 1, 2, 3)
    )
    metrics.advice = [
        NXAdviceRecord(
            "advice/parallel",
            "performance",
            "info",
            "Parallel advice",
            affected_entity_ids=affected_ids,
            structural_join_entity_id=affected_ids[-1],
        )
    ]
    model = tmp_path / "model.vgf"
    model.write_bytes(b"model")
    output = metrics.to_standardized_output(model)
    validate_standardized_output(output)
    result = output["results"][0]
    assert [item["id"] for item in result.get("advice", [])] == (
        ["advice/parallel"] if expected_advice else []
    )


def test_parallel_advice_restores_performance_segment_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prepared VGF IDs in an affected region use the original segment index."""
    model = tmp_path / "model.vgf"
    segment = GCPEVGFSegment(3, "graph", model, SpirvDebugNameMap(), [])
    estimator = NXPerformanceEstimatorPerformanceEstimator(
        tmp_path,
        {
            "nx-performance-estimator": {
                "system_config": "default",
                "compiler_config": "default",
            }
        },
        {},
        collection=_collection(model, [segment]),
    )

    def gather(_path, advice, **_kwargs) -> None:
        advice.append(
            NXAdviceRecord(
                "advice/segment_0/parallel_branches/1_4_2",
                "performance",
                "info",
                "Parallel advice",
                affected_entity_ids=(
                    schema.vgf_source_operator_id(0, 1),
                    schema.vgf_source_operator_id(0, 2),
                ),
                structural_join_entity_id=schema.vgf_source_operator_id(0, 2),
            )
        )

    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance.add_vgf_performance_advice",
        gather,
    )
    advice: list[NXAdviceRecord] = []
    estimator._add_segment_advice(advice, segment)

    assert advice[0].id == "advice/segment_3/parallel_branches/1_4_2"
    assert advice[0].affected_entity_ids == (
        schema.vgf_source_operator_id(3, 1),
        schema.vgf_source_operator_id(3, 2),
    )
    assert advice[0].structural_join_entity_id == schema.vgf_source_operator_id(3, 2)


def _placement_collection(root: Path, placements: tuple[str, ...]) -> NXCollectedData:
    """Collected files with distinct NX estimates and no EE performance files."""
    segments = []
    for index, placement in enumerate(placements):
        directory = root / str(index)
        directory.mkdir()
        model = directory / "model.vgf"
        model.write_bytes(b"model")
        model.with_suffix(".instructions").write_bytes(b"")
        segments.append(GCPEVGFSegment(index, "graph", model, SpirvDebugNameMap(), []))
        nx_row = "1, Add, add;\n" if placement in ("NX", "mixed") else ""
        ee_row = "2, shader;\n" if placement in ("EE", "mixed") else ""
        (directory / "debug.dat").write_text(
            '<table name="tosa_op_id"><![CDATA[\n'
            '"id", "tosa_op", "api_labels"\n' + nx_row + "]]></table>\n"
            '<table name="shader_op_id"><![CDATA[\n'
            '"id", "api_labels"\n' + ee_row + "]]></table>\n",
            encoding="utf-8",
        )
        if nx_row:
            (directory / "performance.dat").write_text(
                '<![CDATA[\n"id", "totalCycles"\n]]>', encoding="utf-8"
            )
            counters = dict.fromkeys(
                ("compute_cycles", "dram_footprint", "inference_time", "infs_per_sec"),
                1,
            )
            counters["total_cycles"] = 10 * (index + 1)
            (directory / "model.json").write_text(
                json.dumps(
                    {
                        "compiled_size": {"value": 1},
                        "network_performance": {
                            name: {"value": value} for name, value in counters.items()
                        },
                    }
                ),
                encoding="utf-8",
            )
    return _collection(segments[0].path, segments)


@pytest.mark.parametrize(
    "placements, status, cycles",
    [
        (("NX",), "ok", 10),
        (("EE",), "skipped", None),
        (("mixed",), "partial", 10),
        (("NX", "EE", "NX"), "partial", 40),
        (("unknown",), "skipped", None),
    ],
)
def test_estimation_reports_only_available_nx_performance(
    tmp_path: Path, placements: tuple[str, ...], status: str, cycles: int | None
) -> None:
    """Return only retained NX estimates, with explicit coverage and skip warnings."""
    collection = _placement_collection(tmp_path, placements)
    estimator = NXPerformanceEstimatorPerformanceEstimator(
        tmp_path,
        {
            "nx-performance-estimator": {
                "system_config": "default",
                "compiler_config": "default",
            }
        },
        {},
        collection=collection,
    )
    output = estimator.estimate(collection.model).to_standardized_output(
        collection.model
    )
    validate_standardized_output(output)
    result = output["results"][0]
    assert result["status"] == status
    assert (
        result["status_summary"]
        == {
            "ok": "Completed",
            "partial": "Partial — estimates cover accelerator execution only",
            "skipped": "Skipped with warnings",
        }[status]
    )
    metrics = {item["name"]: item.get("value") for item in result.get("metrics", [])}
    assert metrics.get("total_cycles") == cycles
    if status == "skipped":
        assert not metrics and not result.get("breakdowns")
        assert any(
            "No operators were reported as placed on NX" in text
            for text in result["warnings"]
        )
    elif status == "partial":
        assert any("EE execution is excluded" in text for text in result["warnings"])
    else:
        assert not result.get("warnings")


def test_direct_estimator_accepts_config_without_dram_settings(tmp_path: Path) -> None:
    """Advice settings do not gate direct performance estimation."""
    options = {
        "system_config": "default",
        "compiler_config": "default",
    }
    estimator = NXPerformanceEstimatorPerformanceEstimator(
        tmp_path,
        {"nx-performance-estimator": options},
        {},
        collection=MagicMock(),
    )
    assert (
        estimator.backend_config.system_config == NXPerformanceEstimatorConfig.DEFAULT
    )


@pytest.mark.parametrize("positional_class", ["segment", "metrics"])
def test_main_positional_constructors_preserve_standardized_output(
    tmp_path: Path, positional_class: str
) -> None:
    """Main's positional arguments retain provenance and warnings when exported."""
    source_id = "source_operator/segment_0/1"
    segment_args: tuple[int, str, list[str], list[str], list[str], dict[str, str]] = (
        0,
        "Graph",
        [],
        [],
        [source_id],
        {source_id: "Conv2d"},
    )
    keyword_segment = NXSegmentPerformanceEntities(
        segment_index=segment_args[0],
        segment_name=segment_args[1],
        chain_ids=segment_args[2],
        cascade_ids=segment_args[3],
        structural_source_operator_ids=segment_args[4],
        structural_source_operator_names=segment_args[5],
    )
    segment = (
        NXSegmentPerformanceEntities(*segment_args)
        if positional_class == "segment"
        else keyword_segment
    )
    config = NXPerformanceEstimatorConfig("default", "default")
    stats = NXModelPerformanceStats(
        compiled_size=0,
        cache_cycles=0,
        cache_read_bytes=0,
        cache_write_bytes=0,
        compute_cycles=50,
        dram_cycles=0,
        dram_read_bytes=0,
        dram_write_bytes=0,
        dram_footprint=0,
        inference_time=1.0,
        infs_per_sec=1000.0,
        total_cycles=100,
    )
    warnings = ["Existing warning"]
    metrics_args: tuple[
        NXPerformanceEstimatorConfig,
        None,
        dict[str, NXOperatorPerformanceStats],
        dict[str, NXOperatorPerformanceStats],
        NXModelPerformanceStats,
        list[NXSegmentPerformanceEntities],
        list[str],
    ] = (config, None, {}, {}, stats, [segment], warnings)
    keyword_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=config,
        performance_db_parser=None,
        chain_performance_metrics={},
        cascade_performance_metrics={},
        model_performance_stats=stats,
        segment_entities=[keyword_segment],
        warnings=warnings,
    )
    metrics = (
        NXPerformanceEstimatorPerformanceMetrics(*metrics_args)
        if positional_class == "metrics"
        else NXPerformanceEstimatorPerformanceMetrics(
            backend_config=config,
            performance_db_parser=None,
            chain_performance_metrics={},
            cascade_performance_metrics={},
            model_performance_stats=stats,
            segment_entities=[segment],
            warnings=warnings,
        )
    )
    model = tmp_path / "model.vgf"
    model.write_bytes(b"model")
    export_args = {
        "run_id": "00000000-0000-4000-8000-000000000001",
        "timestamp": "2026-10-08T00:00:00Z",
    }
    output = metrics.to_standardized_output(model, **export_args)

    assert output == keyword_metrics.to_standardized_output(model, **export_args)
    validate_standardized_output(output)
    result = output["results"][0]
    assert result["warnings"] == warnings
    entities = {entity["id"]: entity for entity in result["entities"]}
    assert entities["segment/0"]["child_ids"] == [source_id]
    assert entities[source_id]["name"] == "Conv2d"


@pytest.mark.parametrize("model_file", ("model.tflite", "model.vgf", "model.pte"))
def test_nx_performance_estimator_performance_estimator(
    tmp_path: Path, model_file: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test class NXPerformanceEstimatorPerformanceEstimator."""
    neural_technology_cfg = NeuralTechnologyConfiguration.load_profile(
        "neural-technology"
    )
    advice_record = NXAdviceRecord("advice/0", "performance", "info", "Backend advice")
    advice_mock = MagicMock(
        side_effect=lambda _path, advice, **_kwargs: advice.append(advice_record)
    )
    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance.add_vgf_performance_advice",
        advice_mock,
    )
    expected_vgf = tmp_path / (model_file if model_file == "model.vgf" else "vgf_file")
    segment = GCPEVGFSegment(
        0,
        "graph",
        expected_vgf,
        SpirvDebugNameMap(debug_name_to_spirv_ids={"known-debug-label": ["1"]}),
        ["source_operator/segment_0/spirv-structural"],
    )
    collection = _collection(tmp_path / model_file, [segment])
    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance.NXPerformanceDatabaseParser",
        MagicMock(
            return_value=MagicMock(
                parse_performance_database=MagicMock(return_value=[])
            )
        ),
    )
    debug_db = {
        "tosa_op_id_to_api_labels": {"545": ["TOSAMUL_spirv_id_716"]},
        "tosa_op_id_to_tosa_op": {"545": ["Mul"]},
    }
    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance.NXDebugDatabaseParser",
        MagicMock(
            return_value=MagicMock(
                parse_debug_database=MagicMock(return_value=debug_db)
            )
        ),
    )
    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.statistics."
        "NXModelPerformanceStats.read_from_json",
        MagicMock(),
    )
    operator_types_mapping = {
        "Identity": "identity_op_type",
        "model/re_lu_7/Relu": "RELU",
    }

    estimator = NXPerformanceEstimatorPerformanceEstimator(
        tmp_path,
        neural_technology_cfg.backend_config,
        operator_types_mapping,
        collection=collection,
    )
    metrics = estimator.estimate(tmp_path / model_file)
    expected_vgf = tmp_path / (model_file if model_file == "model.vgf" else "vgf_file")
    advice_mock.assert_called_once_with(
        expected_vgf, metrics.advice, instructions=collection.instructions[expected_vgf]
    )
    assert metrics.advice == [advice_record]
    assert isinstance(metrics.backend_config, NXPerformanceEstimatorConfig)
    json_dump_path = Path(tmp_path / "nx_performance_statistics.json")
    assert json_dump_path.exists()


def test_nx_performance_estimator_prefixes_subgraph_ids_with_segment_and_kind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw debug DB ids should be namespaced by segment and subgraph kind."""
    advice_mock = MagicMock()
    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance.add_vgf_performance_advice",
        advice_mock,
    )
    dram_advice_mock = MagicMock(wraps=add_dram_traffic_advice)
    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance.add_dram_traffic_advice",
        dram_advice_mock,
    )
    stats_chain = NXOperatorPerformanceStats(
        op_id=["0"],
        op_cycles=4500,
        total_cycles=5000,
        memory={
            "DRAM": {
                "readBytes": 135360,
                "writeBytes": 131072,
                "trafficCycles": 500,
            }
        },
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/segment_0/spirv-0"],
                "operator_types": ["OpType0"],
            }
        ],
    )
    stats_cascade = NXOperatorPerformanceStats(
        op_id=["0"],
        op_cycles=2700,
        total_cycles=3000,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/segment_0/spirv-0"],
                "operator_types": ["OpType0"],
            }
        ],
    )
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=15000,
    )

    class FakePerformanceStats:
        def __init__(self, *args, **kwargs):
            pass

        def process_stats_per_chain(self) -> dict[str, NXOperatorPerformanceStats]:
            return {"5300": stats_chain}

        def process_stats_per_cascade(self) -> dict[str, NXOperatorPerformanceStats]:
            return {"9114": stats_cascade}

        def process_stats_per_stripe(self) -> dict[str, NXOperatorPerformanceStats]:
            raise AssertionError(
                "existing estimator flow must not process extra stripes"
            )

    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance.NXPerformanceDatabaseParser",
        MagicMock(
            return_value=MagicMock(
                parse_performance_database=MagicMock(return_value=[])
            )
        ),
    )
    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance.NXDebugDatabaseParser",
        MagicMock(
            return_value=MagicMock(
                parse_debug_database=MagicMock(
                    return_value={"tosa_op_id_to_api_labels": {"1": ["op"]}}
                )
            )
        ),
    )
    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance.NXPerformanceStats",
        FakePerformanceStats,
    )
    monkeypatch.setattr(
        "mlia.backend.nx_performance_estimator.performance."
        "NXModelPerformanceStats.read_from_json",
        MagicMock(return_value=model_performance),
    )

    model = tmp_path / "segment.vgf"
    collection = _collection(
        model,
        [
            GCPEVGFSegment(
                0,
                "graph_segment_0",
                model,
                SpirvDebugNameMap(),
                ["source_operator/segment_0/spirv-structural"],
            )
        ],
    )
    estimator = NXPerformanceEstimatorPerformanceEstimator(
        tmp_path,
        {
            "nx-performance-estimator": {
                "system_config": "default",
                "compiler_config": "default",
                "dram_coverage_percent": 75,
                "dram_warning_percent": 60,
            }
        },
        {},
        collection=collection,
    )
    metrics = estimator.estimate(model)

    assert set(metrics.chain_performance_metrics) == {"chain/segment_0/5300"}
    assert dram_advice_mock.call_args.kwargs == {
        "coverage_percent": 75,
        "warning_percent": 60,
    }
    advice_mock.assert_called_once_with(
        tmp_path / "segment.vgf", [], instructions=collection.instructions[model]
    )
    assert len(metrics.advice) == 2
    assert metrics.advice[0].affected_entity_ids == ("chain/segment_0/5300",)
    assert metrics.advice[1].entity_id == "chain/segment_0/5300"
    assert "DRAM writes" in metrics.advice[1].message
    assert "100.0%" in metrics.advice[1].message
    assert set(metrics.cascade_performance_metrics) == {"cascade/segment_0/9114"}
    assert metrics.segment_entities == [
        NXSegmentPerformanceEntities(
            segment_index=0,
            segment_name="graph_segment_0",
            chain_ids=["chain/segment_0/5300"],
            cascade_ids=["cascade/segment_0/9114"],
            structural_source_operator_ids=[
                "source_operator/segment_0/spirv-structural"
            ],
        )
    ]
    model.write_bytes(b"test vgf")
    output = metrics.to_standardized_output(
        model_path=model,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )
    validate_standardized_output(output)
    assert "dram_hotspot_min_kib" not in output["backends"][0]["configuration"]
    assert "dram_outlier_min_chains" not in output["backends"][0]["configuration"]
    assert len(output["results"][0].get("advice", [])) == 2
    assert all(
        item["affected_entity_ids"] == ["chain/segment_0/5300"]
        for item in output["results"][0]["advice"]
    )
    assert (
        "top 1 of 1 NX chains account for 100.0%"
        in output["results"][0]["advice"][0]["message"]
    )
    assert (
        "Chain chain/segment_0/5300 accounts for"
        in output["results"][0]["advice"][1]["message"]
    )


def test_nx_performance_estimator_keeps_enable_quantization_out_of_config(
    tmp_path: Path,
) -> None:
    """Runtime converter options should not be forwarded into config dataclass."""
    estimator = NXPerformanceEstimatorPerformanceEstimator(
        tmp_path,
        {
            "nx-performance-estimator": {
                "system_config": "system.ini",
                "compiler_config": "compiler.ini",
                "enable_quantization": False,
            }
        },
        {},
        collection=_collection(tmp_path / "model.vgf", []),
    )

    assert estimator.backend_config.system_config.name == "system.ini"
    assert estimator.backend_config.compiler_config.name == "compiler.ini"


def test_nx_performance_metrics_to_standardized_output(
    tmp_path: Path,
) -> None:
    """Test conversion of NX PerformanceMetrics to standardized output."""
    # Create mock backend config
    mock_config = NXPerformanceEstimatorConfig(
        system_config="default",
        compiler_config="default",
    )

    # Create mock performance database parser
    mock_parser = MagicMock()

    stats_chain_0 = NXOperatorPerformanceStats(
        op_id=["0", "1"],
        op_cycles=4500,
        total_cycles=5000,
        memory={
            "DRAM": {"readBytes": 1024, "writeBytes": 512, "trafficCycles": 300},
            "SystemCache": {"readBytes": 256, "writeBytes": 128, "trafficCycles": 100},
        },
        utilization=[
            {
                "sectionName": "ConvolutionEngine",
                "cycles": "3500",
                "percentage": "70.0%",
            },
            {"sectionName": "Memory", "cycles": "1000", "percentage": "20.0%"},
        ],
        operators=[
            {
                "source_operator_ids": ["source_operator/test-0"],
                "operator_types": ["OpType0"],
            },
            {
                "source_operator_ids": ["source_operator/test-1"],
                "operator_types": ["OpType1"],
            },
        ],
    )

    stats_chain_1 = NXOperatorPerformanceStats(
        op_id=["3", "4"],
        op_cycles=9000,
        total_cycles=10000,
        memory={
            "DRAM": {"readBytes": 2048, "writeBytes": 1024, "trafficCycles": 600},
            "Cache": {"readBytes": 512, "writeBytes": 256, "trafficCycles": 200},
        },
        utilization=[
            {"sectionName": "Compute", "cycles": "7000", "percentage": "70.0%"},
            {"sectionName": "Memory", "cycles": "2000", "percentage": "20.0%"},
        ],
        operators=[
            {
                "source_operator_ids": ["source_operator/test-3"],
                "operator_types": ["OpType3"],
            },
            {
                "source_operator_ids": ["source_operator/test-4"],
                "operator_types": ["OpType4"],
            },
        ],
    )

    stats_stripe = NXOperatorPerformanceStats(
        op_id=["0"],
        op_cycles=2700,
        total_cycles=3000,
        memory={
            "DRAM": {"readBytes": 512, "writeBytes": 256, "trafficCycles": 150},
            "Cache": {"readBytes": 128, "writeBytes": 64, "trafficCycles": 50},
        },
        utilization=[
            {"sectionName": "Compute", "cycles": "2100", "percentage": "70.0%"},
            {"sectionName": "Memory", "cycles": "600", "percentage": "20.0%"},
        ],
        operators=[
            {
                "source_operator_ids": ["source_operator/test-0"],
                "operator_types": ["OpType0"],
            }
        ],
    )

    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=15000,
    )

    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=mock_config,
        performance_db_parser=mock_parser,
        chain_performance_metrics={"chain_0": stats_chain_0, "chain_1": stats_chain_1},
        cascade_performance_metrics={"cascade_0": stats_stripe},
        model_performance_stats=model_performance,
        advice=[
            NXAdviceRecord(
                "advice/0",
                "performance",
                "info",
                "Backend advice",
                "source_operator/test-0",
            ),
            NXAdviceRecord("advice/unlinked", "performance", "info", "Unlinked advice"),
            NXAdviceRecord(
                "advice/missing",
                "performance",
                "info",
                "Missing entity advice",
                "source_operator/missing",
            ),
        ],
    )

    # Create a model file for hash computation
    model_file = tmp_path / "model.tosamlir"
    model_file.write_bytes(b"test nx model content")

    # Call to_standardized_output
    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    # Structure checks
    for key in ("schema_version", "backends", "target", "model", "context", "results"):
        assert key in output

    assert output["schema_version"] == schema.SCHEMA_VERSION
    assert output["results"][0]["advice"] == [
        {
            "id": "advice/0",
            "category": "performance",
            "severity": "info",
            "message": "Backend advice",
            "affected_entity_ids": ["source_operator/test-0"],
        }
    ]

    # Backend checks
    assert len(output["backends"]) == 1
    backend = output["backends"][0]
    assert backend["id"] == "nx-performance-estimator"
    assert backend["name"] == "Neural Accelerator (NX) Performance Estimator"
    assert backend["configuration"]["dram_coverage_percent"] == 50
    assert backend["configuration"]["dram_warning_percent"] == 40

    mock_config.dram_coverage_percent = 75
    mock_config.dram_warning_percent = 60
    customized = perf_metrics.to_standardized_output(model_file)
    assert customized["backends"][0]["configuration"]["dram_coverage_percent"] == 75
    assert customized["backends"][0]["configuration"]["dram_warning_percent"] == 60

    # Target/component checks
    components = output["target"]["components"]
    assert len(components) > 0
    assert any(c["type"] == "gpu" and c["model"] == "nx" for c in components)

    # Check target description mentions neural accelerator
    assert "neural accelerator" in output["target"]["description"].lower()

    # Results/metrics checks
    result = output["results"][0]
    assert result["kind"] == "performance"
    assert result["status"] == "ok"

    breakdowns = result["breakdowns"]
    assert len(breakdowns) == 3

    assert all(
        metric["aggregation"] == "sum"
        for breakdown in breakdowns
        for metric in breakdown["metrics"]
    )
    breakdowns_without_aggregation = [
        {
            **breakdown,
            "metrics": [
                {key: value for key, value in metric.items() if key != "aggregation"}
                for metric in breakdown["metrics"]
            ],
        }
        for breakdown in breakdowns
    ]
    assert breakdowns_without_aggregation == [
        {
            "entity_id": "chain_0",
            "metrics": [
                {"name": "total_cycles", "value": 5000, "unit": "cycles"},
                {"name": "op_cycles", "value": 4500, "unit": "cycles"},
                {"name": "dram_read_bytes", "value": 1024, "unit": "bytes"},
                {"name": "dram_write_bytes", "value": 512, "unit": "bytes"},
                {"name": "dram_traffic_cycles", "value": 300, "unit": "cycles"},
                {"name": "system_cache_read_bytes", "value": 256, "unit": "bytes"},
                {"name": "system_cache_write_bytes", "value": 128, "unit": "bytes"},
                {"name": "system_cache_traffic_cycles", "value": 100, "unit": "cycles"},
                {"name": "convolution_engine_cycles", "value": 3500, "unit": "cycles"},
                {"name": "memory_cycles", "value": 1000, "unit": "cycles"},
            ],
            "id": "chain_0",
        },
        {
            "entity_id": "chain_1",
            "metrics": [
                {"name": "total_cycles", "value": 10000, "unit": "cycles"},
                {"name": "op_cycles", "value": 9000, "unit": "cycles"},
                {"name": "dram_read_bytes", "value": 2048, "unit": "bytes"},
                {"name": "dram_write_bytes", "value": 1024, "unit": "bytes"},
                {"name": "dram_traffic_cycles", "value": 600, "unit": "cycles"},
                {"name": "cache_read_bytes", "value": 512, "unit": "bytes"},
                {"name": "cache_write_bytes", "value": 256, "unit": "bytes"},
                {"name": "cache_traffic_cycles", "value": 200, "unit": "cycles"},
                {"name": "compute_cycles", "value": 7000, "unit": "cycles"},
                {"name": "memory_cycles", "value": 2000, "unit": "cycles"},
            ],
            "id": "chain_1",
        },
        {
            "entity_id": "cascade_0",
            "metrics": [
                {"name": "total_cycles", "value": 3000, "unit": "cycles"},
                {"name": "op_cycles", "value": 2700, "unit": "cycles"},
                {"name": "dram_read_bytes", "value": 512, "unit": "bytes"},
                {"name": "dram_write_bytes", "value": 256, "unit": "bytes"},
                {"name": "dram_traffic_cycles", "value": 150, "unit": "cycles"},
                {"name": "cache_read_bytes", "value": 128, "unit": "bytes"},
                {"name": "cache_write_bytes", "value": 64, "unit": "bytes"},
                {"name": "cache_traffic_cycles", "value": 50, "unit": "cycles"},
                {"name": "compute_cycles", "value": 2100, "unit": "cycles"},
                {"name": "memory_cycles", "value": 600, "unit": "cycles"},
            ],
            "id": "cascade_0",
        },
    ]
    assert result["entities"] == [
        {
            "id": "chain_0",
            "kind": "chain",
            "name": "Chain 0",
            "parent_ids": ["cascade_0"],
            "child_ids": [
                "source_operator/test-0",
                "source_operator/test-1",
            ],
            "placement": "NX",
            "attributes": {"stripe_ids": ["0", "1"]},
        },
        {
            "id": "chain_1",
            "kind": "chain",
            "name": "Chain 1",
            "child_ids": [
                "source_operator/test-3",
                "source_operator/test-4",
            ],
            "placement": "NX",
            "attributes": {"stripe_ids": ["3", "4"]},
        },
        {
            "id": "cascade_0",
            "kind": "cascade",
            "name": "Cascade 0",
            "child_ids": ["chain_0"],
            "placement": "NX",
            "attributes": {"stripe_ids": ["0"]},
        },
        {
            "id": "source_operator/test-0",
            "kind": "source_operator",
            "name": "OpType0",
            "placement": "NX",
            "parent_ids": ["chain_0"],
            "attributes": {"operator_types": ["OpType0"]},
        },
        {
            "id": "source_operator/test-1",
            "kind": "source_operator",
            "name": "OpType1",
            "placement": "NX",
            "parent_ids": ["chain_0"],
            "attributes": {"operator_types": ["OpType1"]},
        },
        {
            "id": "source_operator/test-3",
            "kind": "source_operator",
            "name": "OpType3",
            "placement": "NX",
            "parent_ids": ["chain_1"],
            "attributes": {"operator_types": ["OpType3"]},
        },
        {
            "id": "source_operator/test-4",
            "kind": "source_operator",
            "name": "OpType4",
            "placement": "NX",
            "parent_ids": ["chain_1"],
            "attributes": {"operator_types": ["OpType4"]},
        },
    ]

    metrics = {metric["name"]: metric for metric in result["metrics"]}
    assert len(metrics) == len(result["metrics"])

    assert metrics["inference_time"] == {
        "name": "inference_time",
        "value": 1.5,
        "unit": "ms",
    }
    assert metrics["infs_per_sec"] == {
        "name": "infs_per_sec",
        "value": 666.67,
        "unit": "inferences/s",
    }
    assert metrics["total_cycles"] == {
        "name": "total_cycles",
        "value": 15000,
        "unit": "cycles",
    }
    assert metrics["compute_cycles"] == {
        "name": "compute_cycles",
        "value": 8000,
        "unit": "cycles",
    }
    assert metrics["cache_cycles"] == {
        "name": "cache_cycles",
        "value": 2000,
        "unit": "cycles",
    }
    assert metrics["dram_cycles"] == {
        "name": "dram_cycles",
        "value": 5000,
        "unit": "cycles",
    }
    assert metrics["compiled_size"] == {
        "name": "compiled_size",
        "value": 1024000,
        "unit": "bytes",
    }
    assert metrics["cache_read_bytes"] == {
        "name": "cache_read_bytes",
        "value": 512000,
        "unit": "bytes",
    }
    assert metrics["cache_write_bytes"] == {
        "name": "cache_write_bytes",
        "value": 256000,
        "unit": "bytes",
    }
    assert metrics["dram_read_bytes"] == {
        "name": "dram_read_bytes",
        "value": 2048000,
        "unit": "bytes",
    }
    assert metrics["dram_write_bytes"] == {
        "name": "dram_write_bytes",
        "value": 1024000,
        "unit": "bytes",
    }
    assert metrics["dram_footprint"] == {
        "name": "dram_footprint",
        "value": 4096000,
        "unit": "bytes",
    }

    assert metrics[schema.METRIC_NAME_INFERENCES_PER_SECOND] == {
        "name": schema.METRIC_NAME_INFERENCES_PER_SECOND,
        "value": pytest.approx(1000 / 1.5),
        "unit": schema.UNIT_INFERENCES_PER_SECOND,
    }
    assert metrics[schema.METRIC_NAME_TARGET_UTILIZATION] == {
        "name": schema.METRIC_NAME_TARGET_UTILIZATION,
        "value": pytest.approx(8000 / 15000 * 100),
        "unit": schema.UNIT_PERCENT,
    }

    for metric_name, unit in (
        (schema.METRIC_NAME_ACCELERATOR_OPERATOR_PERCENTAGE, schema.UNIT_PERCENT),
        (schema.METRIC_NAME_CPU_UTILIZATION, schema.UNIT_PERCENT),
        (schema.METRIC_NAME_PEAK_ACTIVATION_MEMORY, schema.UNIT_BYTES),
        (schema.METRIC_NAME_AVERAGE_MEMORY, schema.UNIT_BYTES),
    ):
        metric = metrics[metric_name]
        assert metric["unit"] == unit
        assert metric["availability"] == "unavailable"
        assert "value" not in metric
        assert metric["reason"]


def test_nx_performance_metrics_adds_segment_subgraph_entities(
    tmp_path: Path,
) -> None:
    """Segmented VGF performance output should expose segment hierarchy."""
    stats_chain = NXOperatorPerformanceStats(
        op_id=["0"],
        op_cycles=4500,
        total_cycles=5000,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/segment_7/spirv-0"],
                "operator_types": ["OpType0"],
            }
        ],
    )
    stats_cascade = NXOperatorPerformanceStats(
        op_id=["0"],
        op_cycles=2700,
        total_cycles=3000,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/segment_7/spirv-0"],
                "operator_types": ["OpType0"],
            }
        ],
    )
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={"chain/segment_7/5300": stats_chain},
        cascade_performance_metrics={"cascade/segment_7/9114": stats_cascade},
        model_performance_stats=model_performance,
        segment_entities=[
            NXSegmentPerformanceEntities(
                segment_index=7,
                segment_name="My VGF Segment",
                chain_ids=["chain/segment_7/5300"],
                cascade_ids=["cascade/segment_7/9114"],
                structural_source_operator_ids=[
                    "source_operator/segment_7/spirv-0",
                    "source_operator/segment_7/spirv-999",
                ],
                structural_source_operator_names={
                    "source_operator/segment_7/spirv-999": "Friendly structural op"
                },
            )
        ],
    )
    model_file = tmp_path / "model.vgf"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    entities = {entity["id"]: entity for entity in output["results"][0]["entities"]}
    assert entities["segment/7"] == {
        "id": "segment/7",
        "kind": "segment",
        "name": "My VGF Segment",
        "child_ids": [
            "cascade/segment_7/9114",
            "source_operator/segment_7/spirv-999",
        ],
    }
    assert entities["cascade/segment_7/9114"]["name"] == "My VGF Segment/Cascade 9114"
    assert entities["cascade/segment_7/9114"]["parent_ids"] == ["segment/7"]
    assert entities["cascade/segment_7/9114"]["child_ids"] == ["chain/segment_7/5300"]
    assert entities["chain/segment_7/5300"]["name"] == "My VGF Segment/Chain 5300"
    assert entities["chain/segment_7/5300"]["parent_ids"] == ["cascade/segment_7/9114"]
    assert entities["source_operator/segment_7/spirv-999"] == {
        "id": "source_operator/segment_7/spirv-999",
        "kind": "source_operator",
        "name": "Friendly structural op",
        "parent_ids": ["segment/7"],
    }
    validate_standardized_output(output)


def test_nx_performance_metrics_adds_nn_module_entities_from_debug_stack(
    tmp_path: Path,
) -> None:
    """ExecuTorch nn_module_stack entries should become DAG parent entities."""
    stats_chain = NXOperatorPerformanceStats(
        op_id=["0", "1"],
        op_cycles=4500,
        total_cycles=5000,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/aten_convolution_default"],
                "operator_types": ["Conv2D"],
                "nn_module_stacks": [
                    [
                        {"tracer_key": "<root>", "name": "<root>"},
                        {
                            "tracer_key": "L['model'].features.0",
                            "name": "model.features.0",
                            "module_type": "Conv2d",
                        },
                    ]
                ],
            },
            {
                "source_operator_ids": ["source_operator/aten_relu_default"],
                "operator_types": ["Relu"],
                "nn_module_stacks": [
                    [
                        {"tracer_key": "<root>", "name": "<root>"},
                        {
                            "tracer_key": "L['model'].features.0",
                            "name": "model.features.0",
                            "module_type": "Conv2d",
                        },
                    ]
                ],
            },
        ],
    )
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={"chain_0": stats_chain},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
    )
    model_file = tmp_path / "model.pte"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    result = output["results"][0]
    assert result["entity_kinds"] == [
        {"id": "segment", "child_kinds": ["cascade", "source_operator"]},
        {
            "id": "cascade",
            "parent_kinds": ["segment"],
            "child_kinds": ["chain"],
        },
        {
            "id": "chain",
            "parent_kinds": ["cascade"],
            "child_kinds": ["source_operator", "performance_group"],
        },
        {
            "id": "performance_group",
            "parent_kinds": ["chain"],
            "child_kinds": ["source_operator"],
        },
        {
            "id": "nn_module",
            "parent_kinds": ["nn_module"],
            "child_kinds": ["nn_module", "source_operator"],
        },
    ]
    entities = {entity["id"]: entity for entity in result["entities"]}
    module_id = "nn_module/L['model'].features.0"
    root_module_id = "nn_module/<root>"
    assert entities[root_module_id] == {
        "id": root_module_id,
        "kind": "nn_module",
        "name": "<root>",
        "child_ids": [module_id],
    }
    assert entities[module_id] == {
        "id": module_id,
        "kind": "nn_module",
        "name": "model.features.0",
        "parent_ids": [root_module_id],
        "child_ids": [
            "source_operator/aten_convolution_default",
            "source_operator/aten_relu_default",
        ],
        "attributes": {"module_type": "Conv2d"},
    }
    assert entities["source_operator/aten_convolution_default"]["parent_ids"] == [
        "chain_0",
        module_id,
    ]
    assert entities["source_operator/aten_relu_default"]["parent_ids"] == [
        "chain_0",
        module_id,
    ]
    validate_standardized_output(output)


def test_nx_performance_metrics_adds_code_stack_entities_from_debug_stack(
    tmp_path: Path,
) -> None:
    """ExecuTorch stack_trace entries should become recursive frame entities."""
    stats_chain = NXOperatorPerformanceStats(
        op_id=["0", "1"],
        op_cycles=4500,
        total_cycles=5000,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/aten_convolution_default"],
                "operator_types": ["Conv2D"],
                "code_stacks": [
                    [
                        {
                            "file": "E:\\XPK\\OPPO\\model.py",
                            "line": "214",
                            "function": "forward",
                        },
                        {
                            "file": "E:\\XPK\\OPPO\\IFNet_HDv3.py",
                            "line": "156",
                            "function": "forward",
                        },
                    ]
                ],
            },
            {
                "source_operator_ids": ["source_operator/aten_relu_default"],
                "operator_types": ["Relu"],
                "code_stacks": [
                    [
                        {
                            "file": "E:\\XPK\\OPPO\\model.py",
                            "line": "214",
                            "function": "forward",
                        },
                        {
                            "file": "E:\\XPK\\OPPO\\IFNet_HDv3.py",
                            "line": "156",
                            "function": "forward",
                        },
                    ]
                ],
            },
        ],
    )
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={"chain_0": stats_chain},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
    )
    model_file = tmp_path / "model.pte"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    entities = {entity["id"]: entity for entity in output["results"][0]["entities"]}
    frame_entities = [
        entity for entity in entities.values() if entity["kind"] == "code_stack"
    ]
    assert [entity["name"] for entity in frame_entities] == [
        "model.py:214",
        "IFNet_HDv3.py:156",
    ]

    root_frame, leaf_frame = frame_entities
    assert root_frame["child_ids"] == [leaf_frame["id"]]
    assert root_frame["attributes"] == {
        "file": "E:/XPK/OPPO/model.py",
        "line": 214,
        "function": "forward",
    }
    assert leaf_frame["parent_ids"] == [root_frame["id"]]
    assert leaf_frame["child_ids"] == [
        "source_operator/aten_convolution_default",
        "source_operator/aten_relu_default",
    ]
    assert leaf_frame["attributes"] == {
        "file": "E:/XPK/OPPO/IFNet_HDv3.py",
        "line": 156,
        "function": "forward",
    }
    assert entities["source_operator/aten_convolution_default"]["parent_ids"] == [
        "chain_0",
        leaf_frame["id"],
    ]
    assert entities["source_operator/aten_relu_default"]["parent_ids"] == [
        "chain_0",
        leaf_frame["id"],
    ]
    validate_standardized_output(output)


def test_nx_performance_metrics_preserves_divergent_code_stack_prefixes(
    tmp_path: Path,
) -> None:
    """The same frame under different callers should have distinct prefix entities."""
    stats_chain = NXOperatorPerformanceStats(
        op_id=["0"],
        op_cycles=4500,
        total_cycles=5000,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/aten_add_default"],
                "operator_types": ["Add"],
                "code_stacks": [
                    [
                        {"file": "/tmp/left.py", "line": "1", "function": "forward"},
                        {"file": "/tmp/shared.py", "line": "9", "function": "call"},
                    ],
                    [
                        {"file": "/tmp/right.py", "line": "2", "function": "forward"},
                        {"file": "/tmp/shared.py", "line": "9", "function": "call"},
                    ],
                ],
            },
        ],
    )
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={"chain_0": stats_chain},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
    )
    model_file = tmp_path / "model.pte"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    entities = {entity["id"]: entity for entity in output["results"][0]["entities"]}
    shared_frames = [
        entity
        for entity in entities.values()
        if entity["kind"] == "code_stack" and entity["name"] == "shared.py:9"
    ]
    assert len(shared_frames) == 2
    assert entities["source_operator/aten_add_default"]["parent_ids"] == [
        "chain_0",
        *(entity["id"] for entity in shared_frames),
    ]
    validate_standardized_output(output)


def test_nx_performance_metrics_preserves_divergent_nn_module_paths(
    tmp_path: Path,
) -> None:
    """Operators with sibling module stacks should get multiple module parents."""
    stats_chain = NXOperatorPerformanceStats(
        op_id=["0"],
        op_cycles=4500,
        total_cycles=5000,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/aten_add_default"],
                "operator_types": ["Add"],
                "nn_module_stacks": [
                    [
                        {"tracer_key": "<root>", "name": "<root>"},
                        {"tracer_key": "L['model']", "name": "model"},
                        {"tracer_key": "L['model'].left", "name": "model.left"},
                    ],
                    [
                        {"tracer_key": "<root>", "name": "<root>"},
                        {"tracer_key": "L['model']", "name": "model"},
                        {"tracer_key": "L['model'].right", "name": "model.right"},
                    ],
                ],
            },
        ],
    )
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={"chain_0": stats_chain},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
    )
    model_file = tmp_path / "model.pte"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    entities = {entity["id"]: entity for entity in output["results"][0]["entities"]}
    root_id = "nn_module/<root>"
    model_id = "nn_module/L['model']"
    left_id = "nn_module/L['model'].left"
    right_id = "nn_module/L['model'].right"
    assert entities[root_id]["child_ids"] == [model_id]
    assert entities[model_id]["child_ids"] == [left_id, right_id]
    assert right_id not in entities[left_id].get("child_ids", [])
    assert entities["source_operator/aten_add_default"]["parent_ids"] == [
        "chain_0",
        left_id,
        right_id,
    ]
    validate_standardized_output(output)


def test_nx_performance_metrics_uses_stripe_mapping_for_cascade_children(
    tmp_path: Path,
) -> None:
    """Cascade hierarchy should come from stripe membership, not location overlap."""
    segment_24_chain = NXOperatorPerformanceStats(
        op_id=["144"],
        op_cycles=4500,
        total_cycles=5000,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/segment_24/spirv-411", ""],
                "operator_types": ["OpType0"],
            }
        ],
    )
    segment_24_cascade = NXOperatorPerformanceStats(
        op_id=["144"],
        op_cycles=2700,
        total_cycles=3000,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/segment_24/spirv-411", ""],
                "operator_types": ["OpType0"],
            }
        ],
    )
    segment_32_chain = NXOperatorPerformanceStats(
        op_id=["19"],
        op_cycles=4600,
        total_cycles=5100,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/segment_32/spirv-409", ""],
                "operator_types": ["OpType1"],
            }
        ],
    )
    segment_32_cascade = NXOperatorPerformanceStats(
        op_id=["19"],
        op_cycles=2800,
        total_cycles=3100,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/segment_32/spirv-409", ""],
                "operator_types": ["OpType1"],
            }
        ],
    )
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={
            "chain/segment_24/1664": segment_24_chain,
            "chain/segment_32/1668": segment_32_chain,
        },
        cascade_performance_metrics={
            "cascade/segment_24/2256": segment_24_cascade,
            "cascade/segment_32/2086": segment_32_cascade,
        },
        model_performance_stats=model_performance,
        segment_entities=[
            NXSegmentPerformanceEntities(
                segment_index=24,
                segment_name="graph_segment_12",
                chain_ids=["chain/segment_24/1664"],
                cascade_ids=["cascade/segment_24/2256"],
            ),
            NXSegmentPerformanceEntities(
                segment_index=32,
                segment_name="graph_segment_16",
                chain_ids=["chain/segment_32/1668"],
                cascade_ids=["cascade/segment_32/2086"],
            ),
        ],
    )
    model_file = tmp_path / "model.vgf"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    entities = {entity["id"]: entity for entity in output["results"][0]["entities"]}
    assert entities["cascade/segment_24/2256"]["child_ids"] == ["chain/segment_24/1664"]
    assert entities["chain/segment_24/1664"]["parent_ids"] == [
        "cascade/segment_24/2256"
    ]
    assert entities["cascade/segment_32/2086"]["child_ids"] == ["chain/segment_32/1668"]
    assert entities["chain/segment_32/1668"]["parent_ids"] == [
        "cascade/segment_32/2086"
    ]
    validate_standardized_output(output)


def test_nx_performance_metrics_standardized_output_validates(
    tmp_path: Path,
) -> None:
    """Test NX performance output against the MLIA output schema."""
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
    )
    model_file = tmp_path / "model.tosamlir"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    validate_standardized_output(output)


def test_nx_performance_metrics_handles_zero_total_cycles(tmp_path: Path) -> None:
    """Target utilization should follow the core zero-cycle formula."""
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=0,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
    )
    model_file = tmp_path / "model.tosamlir"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    metrics = {metric["name"]: metric for metric in output["results"][0]["metrics"]}
    assert metrics[schema.METRIC_NAME_TARGET_UTILIZATION] == {
        "name": schema.METRIC_NAME_TARGET_UTILIZATION,
        "value": 0.0,
        "unit": schema.UNIT_PERCENT,
    }


def test_nx_performance_metrics_derives_standard_throughput_from_latency(
    tmp_path: Path,
) -> None:
    """Standard throughput should follow the single-inference latency formula."""
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=2.0,
        infs_per_sec=123.0,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
    )
    model_file = tmp_path / "model.tosamlir"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    metrics = {metric["name"]: metric for metric in output["results"][0]["metrics"]}
    assert metrics["infs_per_sec"] == {
        "name": "infs_per_sec",
        "value": 123.0,
        "unit": schema.UNIT_INFERENCES_PER_SECOND,
    }
    assert metrics[schema.METRIC_NAME_INFERENCES_PER_SECOND] == {
        "name": schema.METRIC_NAME_INFERENCES_PER_SECOND,
        "value": 500.0,
        "unit": schema.UNIT_INFERENCES_PER_SECOND,
    }


def test_nx_performance_metrics_marks_standard_throughput_unavailable_without_latency(
    tmp_path: Path,
) -> None:
    """Standard throughput should not be fabricated from zero latency."""
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=0.0,
        infs_per_sec=0.0,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
    )
    model_file = tmp_path / "model.tosamlir"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    metrics = {metric["name"]: metric for metric in output["results"][0]["metrics"]}
    metric = metrics[schema.METRIC_NAME_INFERENCES_PER_SECOND]
    assert metric["unit"] == schema.UNIT_INFERENCES_PER_SECOND
    assert metric["availability"] == "unavailable"
    assert "value" not in metric
    assert metric["reason"]


def test_nx_performance_metrics_marks_null_backend_values_unavailable(
    tmp_path: Path,
) -> None:
    """Null backend metric values should become availability-aware metrics."""
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=8000,
        dram_cycles=5000,
        dram_read_bytes=None,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=None,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
    )
    model_file = tmp_path / "model.tosamlir"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    metrics = {metric["name"]: metric for metric in output["results"][0]["metrics"]}
    assert metrics["infs_per_sec"] == {
        "name": "infs_per_sec",
        "unit": schema.UNIT_INFERENCES_PER_SECOND,
        "availability": "unavailable",
        "reason": "Backend output did not provide a numeric value for this metric.",
    }
    assert metrics["dram_read_bytes"] == {
        "name": "dram_read_bytes",
        "unit": schema.UNIT_BYTES,
        "availability": "unavailable",
        "reason": "Backend output did not provide a numeric value for this metric.",
    }
    validate_standardized_output(output)


def test_nx_performance_metrics_marks_utilization_unavailable_without_cycles(
    tmp_path: Path,
) -> None:
    """Target utilization should not be fabricated from missing cycle values."""
    model_performance = NXModelPerformanceStats(
        compiled_size=1024000,
        cache_cycles=2000,
        cache_read_bytes=512000,
        cache_write_bytes=256000,
        compute_cycles=None,
        dram_cycles=5000,
        dram_read_bytes=2048000,
        dram_write_bytes=1024000,
        dram_footprint=4096000,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=15000,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
    )
    model_file = tmp_path / "model.tosamlir"
    model_file.write_bytes(b"test nx model content")

    output = perf_metrics.to_standardized_output(
        model_path=model_file,
        backend_name="nx-performance-estimator",
        target_config={"target": "neural-accelerator"},
    )

    metrics = {metric["name"]: metric for metric in output["results"][0]["metrics"]}
    assert metrics[schema.METRIC_NAME_TARGET_UTILIZATION] == {
        "name": schema.METRIC_NAME_TARGET_UTILIZATION,
        "unit": schema.UNIT_PERCENT,
        "availability": "unavailable",
        "reason": "Backend output did not provide a numeric value for this metric.",
    }
    validate_standardized_output(output)


def test_nx_entity_ids_use_kind_namespaces() -> None:
    """NX hierarchy entities begin with their declared entity kind."""
    segment = NXSegmentPerformanceEntities(
        segment_index=7,
        segment_name="segment",
        chain_ids=[],
        cascade_ids=[],
    )

    assert segment.entity_id == "segment/7"
    assert _performance_group_entity_id("chain/segment_7/1178", 0) == (
        "performance_group/segment_7/chain_1178/0"
    )


def test_nx_database_output_preserves_aggregate_chain_breakdowns(
    tmp_path: Path,
) -> None:
    """Database output retains aggregate counters without adding stripe entities."""
    chain_stats = NXOperatorPerformanceStats(
        op_id=["7"],
        op_cycles=45,
        total_cycles=50,
        memory={},
        utilization=[
            {"sectionName": "nx_active", "cycles": 45},
            {"sectionName": "ce_active", "cycles": 30},
        ],
        operators=[
            {
                "source_operator_ids": [],
                "operator_types": ["Conv2D", "Rescale"],
            }
        ],
    )
    model_performance = NXModelPerformanceStats(
        compiled_size=None,
        cache_cycles=None,
        cache_read_bytes=None,
        cache_write_bytes=None,
        compute_cycles=45,
        dram_cycles=None,
        dram_read_bytes=None,
        dram_write_bytes=None,
        dram_footprint=None,
        inference_time=None,
        infs_per_sec=None,
        total_cycles=50,
    )
    chain_id = "chain/segment_0/42"
    stripe_id = "stripe/segment_0/7"
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=None,
        chain_performance_metrics={chain_id: chain_stats},
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
        segment_entities=[
            NXSegmentPerformanceEntities(
                segment_index=0,
                segment_name="segment",
                chain_ids=[chain_id],
                cascade_ids=[],
            )
        ],
    )
    model_file = tmp_path / "model.vgf"
    model_file.write_bytes(b"model")

    output = perf_metrics.to_standardized_output(model_path=model_file)
    result = output["results"][0]
    entities = {entity["id"]: entity for entity in result["entities"]}
    breakdowns = {
        breakdown["entity_id"]: breakdown for breakdown in result["breakdowns"]
    }
    assert stripe_id not in entities
    assert stripe_id not in breakdowns
    assert stripe_id not in entities[chain_id].get("child_ids", [])
    assert not {"stripe", "backend_operator"}.intersection(
        kind["id"] for kind in result["entity_kinds"]
    )
    chain_metrics = {
        metric["name"]: metric for metric in breakdowns[chain_id]["metrics"]
    }
    assert chain_metrics["op_cycles"]["value"] == 45
    assert chain_metrics["nx_active_cycles"]["value"] == 45
    assert chain_metrics["ce_active_cycles"]["value"] == 30
    validate_standardized_output(output)


def test_nx_performance_metrics_projects_breakdowns_across_entity_views(
    tmp_path: Path,
) -> None:
    """Core processing projects backend output once across entity views."""
    single_stats = NXOperatorPerformanceStats(
        op_id=["0"],
        op_cycles=45,
        total_cycles=50,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": ["source_operator/single"],
                "operator_types": ["Single"],
                "code_stacks": [
                    [
                        {"file": "/tmp/model.py", "line": "10", "function": "run"},
                        {"file": "/tmp/layer.py", "line": "20", "function": "run"},
                    ]
                ],
            }
        ],
    )
    multi_stats = NXOperatorPerformanceStats(
        op_id=["1"],
        op_cycles=70,
        total_cycles=80,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": [
                    "source_operator/multi-a",
                    "source_operator/multi-b",
                ],
                "operator_types": ["Fused"],
            },
            {
                "source_operator_ids": [
                    "source_operator/multi-b",
                    "source_operator/multi-a",
                    "source_operator/multi-a",
                ],
                "operator_types": ["Rescale"],
            },
        ],
    )
    model_performance = NXModelPerformanceStats(
        compiled_size=1024,
        cache_cycles=20,
        cache_read_bytes=512,
        cache_write_bytes=256,
        compute_cycles=80,
        dram_cycles=50,
        dram_read_bytes=2048,
        dram_write_bytes=1024,
        dram_footprint=4096,
        inference_time=1.5,
        infs_per_sec=666.67,
        total_cycles=150,
    )
    perf_metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig(
            system_config="default",
            compiler_config="default",
        ),
        performance_db_parser=MagicMock(),
        chain_performance_metrics={
            "chain/segment_0/single": single_stats,
            "chain/segment_0/multi": multi_stats,
        },
        cascade_performance_metrics={},
        model_performance_stats=model_performance,
        segment_entities=[
            NXSegmentPerformanceEntities(
                segment_index=0,
                segment_name="segment",
                chain_ids=[
                    "chain/segment_0/single",
                    "chain/segment_0/multi",
                ],
                cascade_ids=[],
                structural_source_operator_ids=["source_operator/structural"],
                structural_source_operator_names={
                    "source_operator/single": "original.transpose",
                    "source_operator/multi-a": "original.conv;relu",
                    "source_operator/multi-b": "original.conv;relu",
                },
            )
        ],
    )
    model_file = tmp_path / "model.pte"
    model_file.write_bytes(b"test nx model content")

    backend_output = perf_metrics.to_standardized_output(model_path=model_file)
    assert "source_operator/single" not in {
        breakdown["entity_id"]
        for breakdown in backend_output["results"][0]["breakdowns"]
    }

    output = postprocess_standardized_output(
        backend_output,
        ApplicationSettings(filtering=FilteringSettings(collapse=())),
    )
    result = output["results"][0]
    entities = {entity["id"]: entity for entity in result["entities"]}
    breakdowns = {
        breakdown["entity_id"]: breakdown for breakdown in result["breakdowns"]
    }
    breakdown_entity_ids = [
        breakdown["entity_id"] for breakdown in result["breakdowns"]
    ]
    frame_ids = [
        entity_id
        for entity_id, entity in entities.items()
        if entity["kind"] == schema.ENTITY_KIND_CODE_STACK
    ]
    single_chain_id = "chain/segment_0/single"
    multi_chain_id = "chain/segment_0/multi"
    performance_group_id = _performance_group_entity_id(multi_chain_id, 0)

    def metrics_by_name(entity_id: str) -> dict[str, dict[str, object]]:
        return {metric["name"]: metric for metric in breakdowns[entity_id]["metrics"]}

    assert len(frame_ids) == 2
    single_chain_metrics = metrics_by_name(single_chain_id)
    multi_chain_metrics = metrics_by_name(multi_chain_id)
    assert metrics_by_name("source_operator/single") == single_chain_metrics
    assert all(
        metrics_by_name(frame_id) == single_chain_metrics for frame_id in frame_ids
    )
    assert metrics_by_name(performance_group_id) == multi_chain_metrics
    groups = [
        entity for entity in entities.values() if entity["kind"] == "performance_group"
    ]
    assert len(groups) == 1
    assert groups[0]["child_ids"] == [
        "source_operator/multi-a",
        "source_operator/multi-b",
    ]
    assert groups[0]["attributes"]["operator_types"] == ["Fused", "Rescale"]
    assert groups[0]["name"] == "Fused/Rescale"
    for source_id in groups[0]["child_ids"]:
        assert "operator_types" not in entities[source_id].get("attributes", {})
    assert entities["source_operator/single"]["attributes"]["operator_types"] == [
        "Single"
    ]
    assert entities[multi_chain_id]["child_ids"] == [performance_group_id]
    assert entities["source_operator/single"]["name"] == "original.transpose"
    assert entities["source_operator/multi-a"]["name"] == "original.conv;relu"
    assert entities["source_operator/multi-b"]["name"] == "original.conv;relu"
    assert "segment/0" not in breakdowns
    assert "parent_ids" not in entities[single_chain_id]
    assert "parent_ids" not in entities[multi_chain_id]
    assert entities["segment/0"]["child_ids"] == ["source_operator/structural"]
    assert all(
        metric["aggregation"] == "sum"
        for breakdown in result["breakdowns"]
        for metric in breakdown["metrics"]
    )
    assert "source_operator/structural" not in breakdowns
    assert "source_operator/multi-a" not in breakdowns
    assert "source_operator/multi-b" not in breakdowns
    assert breakdown_entity_ids.count("source_operator/single") == 1
    validate_standardized_output(output)


@pytest.mark.parametrize(
    ("second_ids", "group_count"),
    [(["b", "a"], 1), (["b", "c"], 2), (["c", "d"], 2)],
)
def test_source_associations_preserve_scopes_and_provenance(
    tmp_path: Path, second_ids: list[str], group_count: int
) -> None:
    """Only identical scopes coalesce; metadata and measurement totals survive."""
    source_sets = [
        ["source_operator/a", "source_operator/b"],
        [f"source_operator/{value}" for value in second_ids],
    ]
    stats = NXOperatorPerformanceStats(
        op_id=["0"],
        op_cycles=50,
        total_cycles=60,
        memory={},
        utilization=[],
        operators=[
            {
                "source_operator_ids": source_ids,
                "operator_types": [operator_type],
                "nn_module_stacks": [[{"tracer_key": module, "name": module}]],
                "code_stacks": [[{"file": "/tmp/model.py", "line": line}]],
            }
            for source_ids, operator_type, module, line in zip(
                source_sets, ["Conv2D", "Rescale"], ["conv", "relu"], ["10", "20"]
            )
        ],
    )
    metrics = NXPerformanceEstimatorPerformanceMetrics(
        backend_config=NXPerformanceEstimatorConfig("default", "default"),
        performance_db_parser=None,
        chain_performance_metrics={"chain/segment_0/1": stats},
        cascade_performance_metrics={},
        advice=[
            NXAdviceRecord(
                "advice/grouped",
                "performance",
                "info",
                "Grouped NX advice",
                affected_entity_ids=tuple(source_sets[0]),
            )
        ],
        model_performance_stats=NXModelPerformanceStats(
            compiled_size=0,
            cache_cycles=0,
            cache_read_bytes=0,
            cache_write_bytes=0,
            compute_cycles=50,
            dram_cycles=0,
            dram_read_bytes=0,
            dram_write_bytes=0,
            dram_footprint=0,
            inference_time=0,
            infs_per_sec=0,
            total_cycles=60,
        ),
    )
    model_path = tmp_path / "model.vgf"
    model_path.write_bytes(b"model")
    output = postprocess_standardized_output(
        metrics.to_standardized_output(model_path),
        ApplicationSettings(filtering=FilteringSettings(collapse=())),
    )
    validate_standardized_output(output)
    result = output["results"][0]
    assert [item["id"] for item in result.get("advice", [])] == ["advice/grouped"]
    entities = {item["id"]: item for item in result["entities"]}
    groups = [item for item in entities.values() if item["kind"] == "performance_group"]
    assert len(groups) == group_count
    assert {frozenset(group["child_ids"]) for group in groups} == {
        frozenset(source_ids) for source_ids in source_sets
    }
    assert set(entities["chain/segment_0/1"]["child_ids"]) == {
        group["id"] for group in groups
    }
    for module, source_ids in zip(["conv", "relu"], source_sets):
        assert set(entities[f"nn_module/{module}"]["child_ids"]) == set(source_ids)
    for line, source_ids in zip([10, 20], source_sets):
        frame = next(
            item
            for item in entities.values()
            if item["kind"] == "code_stack" and item["attributes"]["line"] == line
        )
        assert set(frame["child_ids"]) == set(source_ids)
    total = next(item for item in result["metrics"] if item["name"] == "total_cycles")
    assert total["value"] == 60
    for breakdown in result["breakdowns"]:
        total = next(
            item for item in breakdown["metrics"] if item["name"] == "total_cycles"
        )
        assert total["value"] == 60
