# SPDX-FileCopyrightText: Copyright 2023-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Backend module for NX Performance Estimator performance estimation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlia
import mlia.core.output_schema as schema
from mlia.backend.nx_performance_estimator.advice import (
    NXAdviceRecord,
    add_dram_traffic_advice,
    add_vgf_performance_advice,
)
from mlia.backend.nx_performance_estimator.config import (
    NXPerformanceEstimatorConfig,
)
from mlia.backend.nx_performance_estimator.debug_info import SpirvDebugNameMap
from mlia.backend.nx_performance_estimator.output_parsing import (
    DebugDatabaseContentsType,
    NXDebugDatabaseParser,
    NXPerformanceDatabaseParser,
    PerformanceDatabaseContentsType,
)
from mlia.backend.nx_performance_estimator.provenance import (
    NXProvenanceEntityBuilder,
    source_operator_ids_from_api_label,
)
from mlia.backend.nx_performance_estimator.config import (
    get_nx_resource_dir,
)
from mlia.backend.nx_performance_estimator.statistics import (
    NXModelPerformanceStats,
    NXOperatorPerformanceStats,
    NXPerformanceStats,
)
from mlia.backend.nx_performance_estimator.vgf import (
    COMPUTE_SEGMENTS_SKIPPED_WARNING,
    GCPEVGFSegment,
)
from mlia.core.performance import PerformanceEstimator, PerformanceObservations
from mlia.nx_utils.boundaries.filesystem import (
    write_user_output_json,
)
from mlia.nx_utils.performance import (
    NX_ENTITY_KINDS,
    NX_MODEL_METRIC_UNITS,
    normalize_nx_model_metrics,
)
from mlia.utils.filesystem import sha256
from mlia.utils.logging import log_action
from mlia.utils.misc import summarize_list

if TYPE_CHECKING:
    from mlia.backend.nx_performance_estimator.results import NXCollectedData

logger = logging.getLogger(__name__)


def _metric_name_part(value: object) -> str:
    """Convert backend metric name fragments to lower snake_case."""
    text = str(value).strip()
    text = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = re.sub(r"[^A-Za-z0-9]+", "_", text)
    return text.strip("_").lower()


def _append_unique_items(target: list[str], items: list[str]) -> None:
    """Append string items while preserving first-seen order."""
    for item in items:
        if item and item not in target:
            target.append(item)


def _group_source_operator_associations(
    operators: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Coalesce identical source sets within a chain without merging metrics.

    Multiple lowered operations can retain the same source label. Represent
    their shared provenance once, preserving all operation types and stacks.
    Overlapping but unequal source sets remain separate associations.
    """
    groups: dict[frozenset[str], dict[str, Any]] = {}
    for operator in operators:
        source_ids = list(
            dict.fromkeys(value for value in operator["source_operator_ids"] if value)
        )
        if not source_ids:
            continue
        group = groups.setdefault(
            frozenset(source_ids),
            {
                "source_operator_ids": source_ids,
                "operator_types": [],
                "nn_module_stacks": [],
                "code_stacks": [],
            },
        )
        for field_name in ("operator_types", "nn_module_stacks", "code_stacks"):
            for value in operator.get(field_name, []):
                if value not in group[field_name]:
                    group[field_name].append(value)
    return list(groups.values())


def _performance_group_entity_id(chain_id: str, operator_index: int) -> str:
    """Return an ID for one shared-source performance association."""
    kind, segment_id, local_id = chain_id.split("/", maxsplit=2)
    if kind != "chain":
        raise ValueError(f"Expected a chain entity ID, got: {chain_id}")
    return f"performance_group/{segment_id}/chain_{local_id}/{operator_index}"


def _subgraph_entity_id(segment_id: str, debug_db_id: str) -> str:
    """Return a kind-namespaced entity ID for a segment-local debug DB ID."""
    kind, separator, local_id = debug_db_id.partition("_")
    if not separator or not local_id:
        raise ValueError(f"Invalid segment-local debug DB ID: {debug_db_id}")
    return f"{kind}/{segment_id}/{local_id}"


def _subgraph_display_name(segment_name: str, debug_db_id: str, kind: str) -> str:
    """Return a readable segment-local subgraph display name."""
    match = re.fullmatch(rf"{re.escape(kind.lower())}_(.+)", debug_db_id)
    suffix = match.group(1) if match else debug_db_id
    label = f"{kind} {suffix}"
    return f"{segment_name}/{label}" if segment_name else label


@dataclass
class NXSegmentPerformanceEntities:
    """Performance entity ids that belong to one VGF segment."""

    segment_index: int
    segment_name: str
    chain_ids: list[str]
    cascade_ids: list[str]
    structural_source_operator_ids: list[str] = field(default_factory=list)
    structural_source_operator_names: dict[str, str] = field(default_factory=dict)
    ee_source_operator_ids: list[str] = field(default_factory=list)

    @property
    def entity_id(self) -> str:
        """Return the standardized entity id for the segment."""
        return f"segment/{self.segment_index}"


@dataclass(frozen=True)
class NXSegmentPerformanceDatabase:
    """Parsed databases and provenance for one original model segment."""

    segment_index: int
    segment_name: str
    debug_database: DebugDatabaseContentsType
    performance_database: PerformanceDatabaseContentsType
    model_performance_stats: NXModelPerformanceStats
    debug_names: SpirvDebugNameMap | None = None
    structural_source_operator_ids: list[str] = field(default_factory=list)
    structural_source_operator_names: dict[str, str] = field(default_factory=dict)


@dataclass
class NXPerformanceEstimatorPerformanceMetrics:
    """Parsed NX estimator and structured-capture performance metrics."""

    backend_config: NXPerformanceEstimatorConfig
    performance_db_parser: NXPerformanceDatabaseParser | None
    chain_performance_metrics: dict[str, NXOperatorPerformanceStats]
    cascade_performance_metrics: dict[str, NXOperatorPerformanceStats]
    model_performance_stats: NXModelPerformanceStats | None
    segment_entities: list[NXSegmentPerformanceEntities] | None = None
    warnings: list[str] | None = None
    advice: list[NXAdviceRecord] | None = None

    mode: schema.ModeType | None = None
    backend_configuration: dict[str, Any] | None = None
    runtime_configuration: dict[str, Any] | None = None
    extensions: dict[str, Any] = field(default_factory=dict)
    model_format: str | None = None
    description: str = "Neural Accelerator (NX) performance estimation"
    status: schema.ResultStatus = schema.ResultStatus.OK

    def _build_breakdown_metrics(
        self, stats: NXOperatorPerformanceStats
    ) -> list[schema.Metric]:
        breakdown_metrics = [
            schema.Metric(
                name="total_cycles",
                value=stats.total_cycles,
                unit="cycles",
                aggregation=schema.AggregationType.SUM,
            ),
            schema.Metric(
                name="op_cycles",
                value=stats.op_cycles,
                unit="cycles",
                aggregation=schema.AggregationType.SUM,
            ),
        ]

        for mem_type, mem_data in stats.memory.items():
            metric_prefix = _metric_name_part(mem_type)
            breakdown_metrics.extend(
                [
                    schema.Metric(
                        name=f"{metric_prefix}_read_bytes",
                        value=mem_data["readBytes"],
                        unit="bytes",
                        aggregation=schema.AggregationType.SUM,
                    ),
                    schema.Metric(
                        name=f"{metric_prefix}_write_bytes",
                        value=mem_data["writeBytes"],
                        unit="bytes",
                        aggregation=schema.AggregationType.SUM,
                    ),
                    schema.Metric(
                        name=f"{metric_prefix}_traffic_cycles",
                        value=mem_data["trafficCycles"],
                        unit="cycles",
                        aggregation=schema.AggregationType.SUM,
                    ),
                ]
            )

        for util in stats.utilization:
            metric_prefix = _metric_name_part(util["sectionName"])
            breakdown_metrics.append(
                schema.Metric(
                    name=f"{metric_prefix}_cycles",
                    value=int(util["cycles"]),
                    unit="cycles",
                    aggregation=schema.AggregationType.SUM,
                )
            )

        return breakdown_metrics

    def to_standardized_output(
        self,
        model_path: Path,
        backend_name: str = "nx-performance-estimator",
        target_config: dict[str, Any] | None = None,
        run_id: str | None = None,
        timestamp: str | None = None,
        cli_arguments: list[str] | None = None,
    ) -> dict[str, Any]:
        """Convert to standardized output format.

        Args:
            model_path: Path to the model file
            backend_name: Name of the backend (default: 'nx-performance-estimator')
            target_config: Target configuration parameters
            run_id: Optional run ID (will be generated if not provided)
            timestamp: Optional ISO 8601 timestamp (will be generated if not provided)
            cli_arguments: Optional CLI arguments used for the run

        Returns:
            Dictionary representing standardized output
        """
        variant = (
            Path(self.backend_config.system_config).stem
            if self.backend_config.system_config != NXPerformanceEstimatorConfig.DEFAULT
            else None
        )
        results = [
            schema.Result(
                kind=schema.ResultKind.PERFORMANCE,
                status=self.status,
                status_summary={
                    schema.ResultStatus.OK: "Completed",
                    schema.ResultStatus.PARTIAL: (
                        "Partial — estimates cover accelerator execution only"
                    ),
                    schema.ResultStatus.SKIPPED: "Skipped with warnings",
                }.get(self.status),
                producer=backend_name,
                mode=self.mode,
                metrics=item.metrics,
                entities=item.entities,
                breakdowns=item.breakdowns,
                entity_kinds=item.entity_kinds,
                warnings=item.warnings,
                advice=self._build_result_advice(item.entities),
            )
            for item in self._build_performance_observations()
        ]
        target_config = target_config or {}
        target_type = target_config.get(
            "target_type", target_config.get("target", "neural-accelerator")
        )
        measured = self.mode == schema.ModeType.MEASURED
        return schema.StandardizedOutput(
            schema_version=schema.SCHEMA_VERSION,
            run_id=run_id
            if run_id is not None
            else schema.StandardizedOutput.create_run_id(),
            timestamp=timestamp
            if timestamp is not None
            else schema.StandardizedOutput.create_timestamp(),
            tool=schema.Tool(name="mlia", version=mlia.__version__),
            target=schema.Target(
                profile_name=target_config.get("profile_name", target_type),
                target_type=target_type,
                components=[
                    schema.Component(
                        type=schema.ComponentType.GPU,
                        family="mali",
                        model="nx",
                        variant=variant,
                    )
                ],
                configuration=target_config,
                description=self.description,
            ),
            model=schema.Model(
                name=model_path.name,
                format=self.model_format
                or model_path.suffix.lower().lstrip(".")
                or "unknown",
                hash=sha256(model_path),
                size_bytes=model_path.stat().st_size,
            ),
            context=schema.Context(
                cli_arguments=cli_arguments or [],
                runtime_configuration=self.runtime_configuration,
            ),
            backends=[
                schema.Backend(
                    id=backend_name,
                    name="Neural Technology Profiling Data"
                    if measured
                    else "Neural Accelerator (NX) Performance Estimator",
                    version="experimental" if measured else "unknown",
                    configuration=self.backend_configuration
                    if self.backend_configuration is not None
                    else self._estimator_backend_configuration(),
                )
            ],
            results=results,
            extensions=self.extensions,
        ).to_dict()

    def _estimator_backend_configuration(self) -> dict[str, Any]:
        """Preserve the estimator configuration for existing callers."""
        return {
            "system_config": Path(self.backend_config.system_config).stem
            if self.backend_config.system_config != NXPerformanceEstimatorConfig.DEFAULT
            else "default",
            "compiler_config": Path(self.backend_config.compiler_config).stem
            if self.backend_config.compiler_config
            != NXPerformanceEstimatorConfig.DEFAULT
            else "default",
            "dram_coverage_percent": self.backend_config.dram_coverage_percent,
            "dram_warning_percent": self.backend_config.dram_warning_percent,
        }

    def _build_result_advice(
        self, entities: list[schema.Entity]
    ) -> list[schema.Advice]:
        """Keep static advice scoped to NX entities retained in this result."""
        entities_by_id = {entity.id: entity for entity in entities}
        structural_ids = {
            source_id
            for segment in self.segment_entities or []
            for source_id in segment.structural_source_operator_ids
        }
        ee_source_ids = {
            source_id
            for segment in self.segment_entities or []
            for source_id in segment.ee_source_operator_ids
        }

        def is_nx_entity(entity_id: str, visited: frozenset[str] = frozenset()) -> bool:
            entity = entities_by_id.get(entity_id)
            if entity is None or entity_id in visited:
                return False
            if entity.placement is not None:
                return entity.placement == schema.PlacementType.NX.value
            performance_parent_ids = [
                parent_id
                for parent_id in entity.parent_ids
                if (parent := entities_by_id.get(parent_id)) is not None
                and parent.kind in {"chain", "performance_group"}
            ]
            return bool(performance_parent_ids) and all(
                is_nx_entity(parent_id, visited | {entity_id})
                for parent_id in performance_parent_ids
            )

        result = []
        for record in self.advice or []:
            affected_ids = record.linked_entity_ids
            join_id = record.structural_join_entity_id

            def is_eligible(entity_id: str) -> bool:
                if entity_id in ee_source_ids:
                    return False
                if is_nx_entity(entity_id):
                    return True
                entity = entities_by_id.get(entity_id)
                return (
                    entity_id == join_id
                    and entity_id in structural_ids
                    and entity is not None
                    and entity.kind == schema.ENTITY_KIND_SOURCE_OPERATOR
                    and entity.placement is None
                    and len(entity.parent_ids) == 1
                    and entity.parent_ids[0].startswith("segment/")
                    and entity.parent_ids[0] in entities_by_id
                )

            if not affected_ids or not all(
                is_eligible(entity_id) for entity_id in affected_ids
            ):
                continue
            result.append(
                schema.Advice(
                    id=record.id,
                    category=schema.AdviceCategory(record.category),
                    severity=schema.AdviceSeverity(record.severity),
                    message=record.message,
                    affected_entity_ids=list(affected_ids),
                )
            )
        return result

    def _build_model_metrics(self) -> list[schema.Metric]:
        """Normalize parsed NX model statistics through the shared metric policy."""
        return normalize_nx_model_metrics(
            [
                schema.Metric(name=name, value=value, unit=unit)
                for name, unit in NX_MODEL_METRIC_UNITS.items()
                if (value := getattr(self.model_performance_stats, name)) is not None
            ]
        )

    def _build_performance_observations(self) -> list[PerformanceObservations]:
        """Project parsed NX statistics and provenance into performance scopes."""
        if self.model_performance_stats is None:
            return [PerformanceObservations(warnings=list(self.warnings or []))]
        metrics = self._build_model_metrics()
        entities: list[schema.Entity] = []
        breakdowns: list[schema.Breakdown] = []
        segment_entities = self.segment_entities or []
        segment_name_by_id = {
            segment.entity_id: segment.segment_name for segment in segment_entities
        }
        chain_segment_by_id = {
            chain_id: segment.entity_id
            for segment in segment_entities
            for chain_id in segment.chain_ids
        }
        cascade_segment_by_id = {
            cascade_id: segment.entity_id
            for segment in segment_entities
            for cascade_id in segment.cascade_ids
        }
        # Segment membership includes structural VGF/SPIR-V operations that may
        # be omitted from GCPE's debug/performance database.
        segment_child_ids: dict[str, list[str]] = {
            segment.entity_id: [] for segment in segment_entities
        }
        source_operator_names = {
            source_id: name
            for segment in segment_entities
            for source_id, name in segment.structural_source_operator_names.items()
        }
        provenance_builder = NXProvenanceEntityBuilder()
        performance_group_entities: dict[str, schema.Entity] = {}
        chain_entity_indexes: dict[str, int] = {}
        for chain_id, stats in self.chain_performance_metrics.items():
            entity_id = chain_id
            chain_entity_indexes[chain_id] = len(entities)
            segment_entity_id = chain_segment_by_id.get(entity_id)
            breakdown_metrics = self._build_breakdown_metrics(stats)
            child_ids = []
            for operator_index, operator in enumerate(
                _group_source_operator_associations(stats.operators)
            ):
                source_operator_ids = operator["source_operator_ids"]
                if len(source_operator_ids) == 1:
                    association_entity_id = source_operator_ids[0]
                    child_ids.append(association_entity_id)
                    association_parent_ids = [entity_id]
                else:
                    association_entity_id = _performance_group_entity_id(
                        entity_id, operator_index
                    )
                    child_ids.append(association_entity_id)
                    association_parent_ids = [association_entity_id]
                    performance_group_entities[association_entity_id] = schema.Entity(
                        id=association_entity_id,
                        kind="performance_group",
                        name="/".join(operator["operator_types"]),
                        parent_ids=[entity_id],
                        child_ids=source_operator_ids,
                        attributes={
                            "operator_types": list(operator["operator_types"]),
                        },
                    )

                for source_operator_id in source_operator_ids:
                    provenance_builder.add_source_operator(
                        source_operator_id,
                        name=source_operator_names.get(
                            source_operator_id, "/".join(operator["operator_types"])
                        ),
                        # Group membership alone does not establish each
                        # candidate source operator's individual placement.
                        placement=(
                            schema.PlacementType.NX.value
                            if len(source_operator_ids) == 1
                            else None
                        ),
                        attributes=(
                            {"operator_types": list(operator["operator_types"])}
                            if len(source_operator_ids) == 1
                            else None
                        ),
                        parent_ids=association_parent_ids,
                        nn_module_stacks=operator.get("nn_module_stacks", []),
                        code_stacks=operator.get("code_stacks", []),
                    )

            entities.append(
                schema.Entity(
                    id=entity_id,
                    kind="chain",
                    placement=schema.PlacementType.NX.value,
                    name=_subgraph_display_name(
                        segment_name_by_id.get(segment_entity_id, "")
                        if segment_entity_id
                        else "",
                        entity_id.rsplit("/", maxsplit=1)[-1],
                        "Chain",
                    ),
                    parent_ids=[],
                    child_ids=child_ids,
                    attributes={"stripe_ids": list(stats.op_id)},
                )
            )
            breakdowns.append(
                schema.Breakdown(
                    entity_id=entity_id,
                    metrics=breakdown_metrics,
                    id=chain_id,
                    qualifiers={},
                )
            )

        for cascade_id, stats in self.cascade_performance_metrics.items():
            entity_id = cascade_id
            segment_entity_id = cascade_segment_by_id.get(entity_id)
            if segment_entity_id is not None:
                segment_child_ids.setdefault(segment_entity_id, []).append(entity_id)
            # Chain and cascade stats are both aggregated from stripe rows, where
            # the debug database explicitly maps each stripe to one chain and
            # one cascade. Use that shared stripe membership for hierarchy
            # instead of matching source locations, which can be blank or shared.
            cascade_stripe_ids = set(stats.op_id)
            child_ids = [
                chain_id
                for chain_id, chain_stats in self.chain_performance_metrics.items()
                if chain_segment_by_id.get(chain_id) == segment_entity_id
                and any(
                    stripe_id in cascade_stripe_ids for stripe_id in chain_stats.op_id
                )
            ]
            for chain_entity_index in (
                chain_entity_indexes[chain_id]
                for chain_id in child_ids
                if chain_id in chain_entity_indexes
            ):
                chain_entity = entities[chain_entity_index]
                for parent_id in chain_entity.parent_ids:
                    if parent_id in segment_child_ids:
                        segment_child_ids[parent_id] = [
                            child_id
                            for child_id in segment_child_ids[parent_id]
                            if child_id != chain_entity.id
                        ]
                entities[chain_entity_index] = schema.Entity(
                    id=chain_entity.id,
                    kind=chain_entity.kind,
                    name=chain_entity.name,
                    placement=chain_entity.placement,
                    parent_ids=[entity_id],
                    child_ids=chain_entity.child_ids,
                    attributes=chain_entity.attributes,
                    stack_trace=chain_entity.stack_trace,
                )
            breakdown_metrics = self._build_breakdown_metrics(stats)

            entities.append(
                schema.Entity(
                    id=entity_id,
                    kind="cascade",
                    placement=schema.PlacementType.NX.value,
                    name=_subgraph_display_name(
                        segment_name_by_id.get(segment_entity_id, "")
                        if segment_entity_id
                        else "",
                        entity_id.rsplit("/", maxsplit=1)[-1],
                        "Cascade",
                    ),
                    parent_ids=[segment_entity_id] if segment_entity_id else [],
                    child_ids=child_ids,
                    attributes={"stripe_ids": list(stats.op_id)},
                )
            )
            breakdowns.append(
                schema.Breakdown(
                    entity_id=entity_id,
                    metrics=breakdown_metrics,
                    id=cascade_id,
                    qualifiers={},
                )
            )

        entities.extend(provenance_builder.hierarchy_entities())
        entities.extend(performance_group_entities.values())

        for segment in segment_entities:
            for source_operator_id in segment.structural_source_operator_ids:
                if provenance_builder.has_source_operator(source_operator_id):
                    continue
                provenance_builder.add_source_operator(
                    source_operator_id,
                    name=segment.structural_source_operator_names.get(
                        source_operator_id, source_operator_id
                    ),
                    placement=None,
                    parent_ids=[segment.entity_id],
                )
                segment_child_ids.setdefault(segment.entity_id, []).append(
                    source_operator_id
                )

        entities.extend(provenance_builder.source_entities())

        for segment_entity_id in sorted(segment_child_ids):
            entities.append(
                schema.Entity(
                    id=segment_entity_id,
                    kind="segment",
                    name=segment_name_by_id.get(segment_entity_id, segment_entity_id),
                    child_ids=list(dict.fromkeys(segment_child_ids[segment_entity_id])),
                )
            )

        return [
            PerformanceObservations(
                metrics=metrics,
                entities=entities,
                breakdowns=breakdowns,
                entity_kinds=[
                    schema.EntityKind.from_dict(
                        {
                            **kind.to_dict(),
                            "child_kinds": [
                                child
                                for child in kind.child_kinds
                                if child not in {"backend_operator", "stripe"}
                            ],
                        }
                    )
                    for kind in NX_ENTITY_KINDS
                    if kind.id not in {"backend_operator", "stripe"}
                ],
                warnings=list(self.warnings or []),
            )
        ]


def _sum_optional_numbers(left: Any, right: Any) -> Any:
    if left is None or right is None:
        return None
    return left + right


def _max_optional_numbers(left: Any, right: Any) -> Any:
    if left is None:
        return right
    if right is None:
        return left
    return max(left, right)


def _combine_model_performance_stats(
    left: NXModelPerformanceStats, right: NXModelPerformanceStats
) -> NXModelPerformanceStats:
    total_inference_time = _sum_optional_numbers(
        left.inference_time, right.inference_time
    )
    return NXModelPerformanceStats(
        compiled_size=_sum_optional_numbers(left.compiled_size, right.compiled_size),
        cache_cycles=_sum_optional_numbers(left.cache_cycles, right.cache_cycles),
        cache_read_bytes=_sum_optional_numbers(
            left.cache_read_bytes, right.cache_read_bytes
        ),
        cache_write_bytes=_sum_optional_numbers(
            left.cache_write_bytes, right.cache_write_bytes
        ),
        compute_cycles=_sum_optional_numbers(left.compute_cycles, right.compute_cycles),
        dram_cycles=_sum_optional_numbers(left.dram_cycles, right.dram_cycles),
        dram_read_bytes=_sum_optional_numbers(
            left.dram_read_bytes, right.dram_read_bytes
        ),
        dram_write_bytes=_sum_optional_numbers(
            left.dram_write_bytes, right.dram_write_bytes
        ),
        dram_footprint=_max_optional_numbers(left.dram_footprint, right.dram_footprint),
        inference_time=total_inference_time,
        infs_per_sec=(1000 / total_inference_time if total_inference_time else None),
        total_cycles=_sum_optional_numbers(left.total_cycles, right.total_cycles),
    )


def _prefix_segment_entity_stats(stats: dict, segment_id: str, kind: str) -> dict:
    return {
        _subgraph_entity_id(segment_id, f"{kind}_{key}"): value
        for key, value in stats.items()
    }


def _skipped_compute_segments_warnings(segment_indexes: list[int]) -> list[str]:
    if not segment_indexes:
        return []
    return [
        COMPUTE_SEGMENTS_SKIPPED_WARNING.format(
            segments=summarize_list(segment_indexes)
        )
    ]


def build_performance_metrics_from_segment_databases(
    *,
    backend_config: NXPerformanceEstimatorConfig,
    segment_databases: list[NXSegmentPerformanceDatabase],
    performance_db_parser: NXPerformanceDatabaseParser | None = None,
    warnings: list[str] | None = None,
) -> NXPerformanceEstimatorPerformanceMetrics:
    """Run shared correlation, aggregation, and total construction per segment."""
    if not segment_databases:
        raise ValueError("No graph segment performance databases were provided.")

    stats_per_chain: dict[str, NXOperatorPerformanceStats] = {}
    stats_per_cascade: dict[str, NXOperatorPerformanceStats] = {}
    model_performance_stats: NXModelPerformanceStats | None = None
    segment_entities: list[NXSegmentPerformanceEntities] = []

    for segment in segment_databases:
        ee_source_operator_ids: list[str] = []
        for labels in segment.debug_database.get(
            "shader_op_id_to_api_labels", {}
        ).values():
            for label in labels:
                _append_unique_items(
                    ee_source_operator_ids,
                    source_operator_ids_from_api_label(
                        label, segment.segment_index, segment.debug_names
                    ),
                )
        perf_stats = NXPerformanceStats(
            debug_db=segment.debug_database,
            performance_db=segment.performance_database,
            segment_index=segment.segment_index,
            debug_names=segment.debug_names,
        )
        segment_id = f"segment_{segment.segment_index}"
        segment_chain_stats = _prefix_segment_entity_stats(
            perf_stats.process_stats_per_chain(), segment_id, "chain"
        )
        segment_cascade_stats = _prefix_segment_entity_stats(
            perf_stats.process_stats_per_cascade(), segment_id, "cascade"
        )
        stats_per_chain.update(segment_chain_stats)
        stats_per_cascade.update(segment_cascade_stats)
        segment_entities.append(
            NXSegmentPerformanceEntities(
                segment_index=segment.segment_index,
                segment_name=segment.segment_name,
                chain_ids=list(segment_chain_stats),
                cascade_ids=list(segment_cascade_stats),
                structural_source_operator_ids=list(
                    segment.structural_source_operator_ids
                ),
                structural_source_operator_names=dict(
                    segment.structural_source_operator_names
                ),
                ee_source_operator_ids=ee_source_operator_ids,
            )
        )
        model_performance_stats = (
            segment.model_performance_stats
            if model_performance_stats is None
            else _combine_model_performance_stats(
                model_performance_stats, segment.model_performance_stats
            )
        )

    if model_performance_stats is None:  # pragma: no cover - guarded above
        raise AssertionError("Expected model performance statistics.")
    return NXPerformanceEstimatorPerformanceMetrics(
        backend_config=backend_config,
        performance_db_parser=performance_db_parser,
        chain_performance_metrics=stats_per_chain,
        cascade_performance_metrics=stats_per_cascade,
        model_performance_stats=model_performance_stats,
        segment_entities=segment_entities,
        warnings=list(warnings or []),
    )


class NXPerformanceEstimatorPerformanceEstimator(
    PerformanceEstimator[Path | Any, NXPerformanceEstimatorPerformanceMetrics]
):
    """Performance estimator for the Neural Accelerator Performance Estimator."""

    resource_dir = get_nx_resource_dir()

    def __init__(
        self,
        output_dir: Path,
        backend_config: dict,
        operator_types_mapping: dict,
        *,
        collection: NXCollectedData,
    ) -> None:
        """Init performance estimator."""
        backend_options = dict(backend_config.get("nx-performance-estimator", {}))
        backend_options.pop("enable_quantization", None)
        self.backend_config = NXPerformanceEstimatorConfig(**backend_options)
        self.backend_config.set_config_dir(self.resource_dir)
        self.output_dir = output_dir
        self.operator_types_mapping = operator_types_mapping
        self.collection = collection

    def estimate(
        self,
        model: Path | Any,
    ) -> NXPerformanceEstimatorPerformanceMetrics:
        """Estimate performance."""
        with log_action("Getting the performance data..."):
            return self._estimate_gcpe_segments(
                self.collection.segments,
                self.collection.segments.skipped_compute_segments,
            )

    def _add_segment_advice(
        self, advice: list[NXAdviceRecord], segment: GCPEVGFSegment
    ) -> None:
        """Gather prepared-segment advice and restore original segment IDs."""
        segment_advice: list[NXAdviceRecord] = []
        add_vgf_performance_advice(
            segment.path,
            segment_advice,
            instructions=self.collection.instructions[segment.path],
        )
        for record in segment_advice:
            entity_id = record.entity_id
            if entity_id is not None:
                entity_id = entity_id.replace(
                    "source_operator/segment_0/",
                    f"source_operator/segment_{segment.segment_index}/",
                    1,
                )
            affected_entity_ids = tuple(
                item.replace(
                    "source_operator/segment_0/",
                    f"source_operator/segment_{segment.segment_index}/",
                    1,
                )
                for item in record.affected_entity_ids
            )
            structural_join_entity_id = record.structural_join_entity_id
            if structural_join_entity_id is not None:
                structural_join_entity_id = structural_join_entity_id.replace(
                    "source_operator/segment_0/",
                    f"source_operator/segment_{segment.segment_index}/",
                    1,
                )
            # Prepared files have local segment zero; keep original namespaces.
            advice.append(
                replace(
                    record,
                    id=record.id.replace(
                        "advice/segment_0/",
                        f"advice/segment_{segment.segment_index}/",
                        1,
                    ),
                    entity_id=entity_id,
                    affected_entity_ids=affected_entity_ids,
                    structural_join_entity_id=structural_join_entity_id,
                )
            )

    def _estimate_gcpe_segments(
        self,
        gcpe_segments: list[GCPEVGFSegment],
        skipped_compute_segments: list[int] | None = None,
    ) -> NXPerformanceEstimatorPerformanceMetrics:
        if not gcpe_segments:
            raise ValueError("No VGF graph segments found for GCPE estimation.")

        perf_db_parser = None
        advice: list[NXAdviceRecord] = []
        segment_databases: list[NXSegmentPerformanceDatabase] = []
        has_ee_placement = False
        for gcpe_segment in gcpe_segments:
            output = self.collection.outputs[gcpe_segment.path]
            debug_names = getattr(gcpe_segment, "debug_names", None)
            debug_db = NXDebugDatabaseParser(
                Path(output.debug_database),
                known_api_labels=(
                    list(debug_names.debug_name_to_spirv_ids)
                    if debug_names is not None
                    else None
                ),
            ).parse_debug_database()
            has_ee_placement |= bool(debug_db.get("shader_op_id_to_api_labels"))
            if not debug_db.get("tosa_op_id_to_api_labels"):
                continue
            self._add_segment_advice(advice, gcpe_segment)
            perf_db_parser = NXPerformanceDatabaseParser(
                db_path=Path(output.performance_database)
            )
            performance_db = perf_db_parser.parse_performance_database()
            segment_databases.append(
                NXSegmentPerformanceDatabase(
                    segment_index=gcpe_segment.segment_index,
                    segment_name=getattr(
                        gcpe_segment,
                        "segment_name",
                        f"segment_{gcpe_segment.segment_index}",
                    ),
                    debug_database=debug_db,
                    performance_database=performance_db,
                    model_performance_stats=NXModelPerformanceStats.read_from_json(
                        output.model_performance
                    ),
                    debug_names=debug_names,
                    structural_source_operator_ids=list(
                        getattr(gcpe_segment, "structural_source_operator_ids", [])
                    ),
                    structural_source_operator_names=dict(
                        getattr(gcpe_segment, "structural_source_operator_names", {})
                    ),
                )
            )

        warnings = _skipped_compute_segments_warnings(skipped_compute_segments or [])
        if not segment_databases:
            return NXPerformanceEstimatorPerformanceMetrics(
                backend_config=self.backend_config,
                performance_db_parser=None,
                chain_performance_metrics={},
                cascade_performance_metrics={},
                model_performance_stats=None,
                status=schema.ResultStatus.SKIPPED,
                warnings=[
                    "No operators were reported as placed on NX. Performance analysis "
                    "was skipped; EE performance cannot be estimated.",
                    *warnings,
                ],
            )
        if has_ee_placement:
            warnings.append(
                "Not all operators are placed on NX. These estimates cover only "
                "NX execution; EE execution is excluded. They do not represent "
                "whole-model latency or throughput."
            )
        elif len(segment_databases) < len(gcpe_segments):
            warnings.append(
                "Some graph segments have no reported NX placement and are excluded "
                "from performance estimates. These are not whole-model estimates."
            )

        metrics = build_performance_metrics_from_segment_databases(
            backend_config=self.backend_config,
            segment_databases=segment_databases,
            performance_db_parser=perf_db_parser,
            warnings=warnings,
        )
        advice.extend(
            add_dram_traffic_advice(
                metrics.chain_performance_metrics,
                coverage_percent=self.backend_config.dram_coverage_percent,
                warning_percent=self.backend_config.dram_warning_percent,
            )
        )
        metrics.advice = advice
        if warnings:
            metrics.status = schema.ResultStatus.PARTIAL
        self.json_dump(
            metrics.chain_performance_metrics,
            self.output_dir / "nx_performance_statistics.json",
        )
        return metrics

    def json_dump(self, stats_per_chain: dict, output_file_path: Path) -> None:
        """Make a json dump of the stats_per_chain dict."""
        json_serializable_stats = {
            key: obj.to_dict() for key, obj in stats_per_chain.items()
        }
        write_user_output_json(output_file_path, json_serializable_stats)
