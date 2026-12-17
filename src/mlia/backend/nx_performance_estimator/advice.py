# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Advice generation for NX Performance Estimator results."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from functools import partial
from math import prod
from pathlib import Path
from typing import TypeAlias

import mlia.core.output_schema as schema
from mlia.backend.nx_performance_estimator.statistics import NXOperatorPerformanceStats
from mlia.backend.nx_performance_estimator.vgf import (
    for_each_collected_instruction,
    for_each_vgf_op,
)

_OP_EXT_INST_IMPORT = 11
_OP_EXT_INST = 12
_OP_TYPE_INT = 21
_OP_TYPE_FLOAT = 22
_OP_TYPE_ARRAY = 28
_OP_CONSTANT = 43
_OP_CONSTANT_COMPOSITE = 44
_OP_TYPE_TENSOR_ARM = 4163
_OP_GRAPH_INPUT_ARM = 4184
_OP_GRAPH_SET_OUTPUT_ARM = 4185
_TOSA_CONV2D = 2
_TOSA_DEPTHWISE_CONV2D = 4
_TOSA_CLAMP = 10
_TOSA_ADD = 14
_TOSA_CONCAT = 54
_TOSA_CAST = 64
_TOSA_RESCALE = 65
_TOSA_INSTRUCTION_SET = "TOSA.001000.1"
_SKIP_CONNECTION_SIZE_THRESHOLD = 128 * 1024
# Tensor-producing instructions relevant to constant and computed weights:
# constants, loads, composite extracts, copies, graph constants/inputs, and TOSA.
_TENSOR_VALUE_OPCODES = {12, 43, 44, 46, 61, 81, 83, 4181, 4184, 4461}


@dataclass
class NXAdviceRecord:
    """A single advice record."""

    id: str
    category: str
    severity: str
    message: str
    entity_id: str | None = None
    affected_entity_ids: tuple[str, ...] = ()
    structural_join_entity_id: str | None = None

    @property
    def linked_entity_ids(self) -> tuple[str, ...]:
        """Return legacy and region links in their original order without duplicates."""
        return tuple(
            dict.fromkeys(
                ((self.entity_id,) if self.entity_id is not None else ())
                + self.affected_entity_ids
            )
        )


@dataclass(frozen=True)
class ParallelBranchMatch:
    """Similar paths from one TOSA result to one join in a graph segment."""

    segment_index: int
    fork_id: int
    join_id: int
    branches: tuple[tuple[int, ...], ...]


_SpirvId: TypeAlias = int


@dataclass(frozen=True)
class _TosaGraphOperation:
    """Only the dataflow and signature operands needed for branch matching."""

    opcode: int
    data_inputs: tuple[_SpirvId, ...]
    attributes: tuple[_SpirvId, ...] = ()
    weight_id: _SpirvId | None = None


# TOSA.001000.1 operand positions, after the five-word OpExtInst prefix.
# Unknown operations are excluded instead of treating attribute IDs as edges.
_UNARY_GRAPH_OPERANDS: dict[int, tuple[int, int]] = {
    _TOSA_CONV2D: (10, 5),
    _TOSA_DEPTHWISE_CONV2D: (10, 5),
    _TOSA_CLAMP: (4, 3),
    _TOSA_CAST: (1, 0),
    _TOSA_RESCALE: (10, 5),
}


@dataclass
class _SpirvAdvicePredicates:
    """Result IDs reachable from a depthwise 3x3 through RESCALE operations."""

    depthwise3x3_result_ids: set[_SpirvId] = field(default_factory=set)

    def add_depthwise3x3(self, result_id: _SpirvId) -> None:
        self.depthwise3x3_result_ids.add(result_id)

    def add_rescale(self, input_id: _SpirvId, result_id: _SpirvId) -> None:
        """Carry eligibility through a connected RESCALE operation."""
        if input_id in self.depthwise3x3_result_ids:
            self.depthwise3x3_result_ids.add(result_id)

    def is_direct_depthwise3x3_to_conv1x1(
        self,
        input_id: _SpirvId,
        kernel_height: int,
        kernel_width: int,
    ) -> bool:
        return (kernel_height, kernel_width) == (1, 1) and (
            input_id in self.depthwise3x3_result_ids
        )


@dataclass
class _SpirvSegmentState:
    """A helper struct for SPIR-V module lookups while traversals."""

    tosa_sets: set[_SpirvId] = field(default_factory=set)
    integer_types: dict[_SpirvId, tuple[int, bool]] = field(default_factory=dict)
    float_types: dict[_SpirvId, int] = field(default_factory=dict)
    element_bit_widths: dict[_SpirvId, int] = field(default_factory=dict)
    integers: dict[_SpirvId, int] = field(default_factory=dict)
    floats: dict[_SpirvId, tuple[int, int]] = field(default_factory=dict)
    shape_array_lengths: dict[_SpirvId, int] = field(default_factory=dict)
    shapes: dict[_SpirvId, tuple[int, ...]] = field(default_factory=dict)
    tensor_shapes: dict[_SpirvId, tuple[int, ...] | None] = field(default_factory=dict)
    value_types: dict[_SpirvId, _SpirvId] = field(default_factory=dict)
    value_shapes: dict[_SpirvId, tuple[int, ...] | None] = field(default_factory=dict)
    tensor_sizes: dict[_SpirvId, int] = field(default_factory=dict)
    value_sizes: dict[_SpirvId, int] = field(default_factory=dict)
    parents: dict[_SpirvId, set[_SpirvId]] = field(default_factory=dict)
    repeated_tosa_operands: set[_SpirvId] = field(default_factory=set)
    graph_inputs: set[_SpirvId] = field(default_factory=set)
    graph_outputs: set[_SpirvId] = field(default_factory=set)
    graph_ops: dict[_SpirvId, _TosaGraphOperation] = field(default_factory=dict)
    advice_predicates: _SpirvAdvicePredicates = field(
        default_factory=_SpirvAdvicePredicates
    )


def _spirv_op_callback(
    segment_idx: int,
    operation: bytes,
    out_advice: list[NXAdviceRecord],
    segment_state: dict[int, _SpirvSegmentState],
    collect_graph: bool = False,
) -> None:
    if len(operation) < 4:
        return
    header = struct.unpack_from("<I", operation)[0]
    word_count = header >> 16
    if word_count * 4 != len(operation):
        return
    opcode = header & 0xFFFF
    # Inspect only the prefix needed for metadata, not weight payloads.
    words = struct.unpack_from(f"<{min(word_count, 15)}I", operation)
    segment_data = segment_state.setdefault(segment_idx, _SpirvSegmentState())

    if opcode == _OP_EXT_INST_IMPORT and word_count >= 3:
        # words: [header, result_id, ...NUL-terminated UTF-8 name packed into words].
        _header, result_id, *_name_words = words
        name = operation[8:].split(b"\0", 1)[0].decode("utf-8", errors="replace")
        if name == _TOSA_INSTRUCTION_SET:
            segment_data.tosa_sets.add(result_id)
    elif opcode == _OP_TYPE_INT and word_count == 4:
        # words: [header, type_id, bit_width, signedness (0=unsigned, 1=signed)].
        _header, type_id, bit_width, signedness = words
        segment_data.integer_types[type_id] = (bit_width, bool(signedness))
        segment_data.element_bit_widths[type_id] = bit_width
    elif opcode == _OP_TYPE_FLOAT and word_count >= 3:
        # words: [header, type_id, bit_width, optional floating-point encoding].
        _header, type_id, bit_width, *_encoding = words
        segment_data.float_types[type_id] = bit_width
        segment_data.element_bit_widths[type_id] = bit_width
    elif opcode == _OP_CONSTANT and word_count >= 4:
        # words: [header, type_id, result_id, ...literal value words].
        # A 64-bit integer uses two value words, least-significant word first.
        _header, type_id, result_id, *_value_words = words
        integer_type = segment_data.integer_types.get(type_id)
        if integer_type is not None:
            width, signed = integer_type
            if 0 < width <= 64 and word_count == 3 + (width + 31) // 32:
                value = int.from_bytes(operation[12:], "little") & ((1 << width) - 1)
                if signed and value & (1 << (width - 1)):
                    value -= 1 << width
                segment_data.integers[result_id] = value
        float_width = segment_data.float_types.get(type_id)
        if float_width in (16, 32, 64) and word_count == 3 + (float_width + 31) // 32:
            bits = int.from_bytes(operation[12:], "little") & ((1 << float_width) - 1)
            segment_data.floats[result_id] = (float_width, bits)
    elif opcode == _OP_TYPE_ARRAY and word_count == 4:
        # words: [header, type_id, element_type_id, length_constant_id].
        # OpTypeTensorARM shapes are integer arrays, not tensor constants.
        _header, type_id, element_type_id, length_id = words
        length = segment_data.integers.get(length_id)
        if (
            element_type_id in segment_data.integer_types
            and length is not None
            and length > 0
        ):
            segment_data.shape_array_lengths[type_id] = length
    elif opcode == _OP_CONSTANT_COMPOSITE and word_count >= 3:
        # words: [header, type_id, result_id, ...constituent_ids].
        _header, type_id, result_id, *_constituent_ids = words
        # Check the shape-array type before traversing operands: quantized tensor
        # constants also contain integer IDs, but their payloads can be enormous.
        if segment_data.shape_array_lengths.get(type_id) == word_count - 3:
            dimensions = []
            for (dimension_id,) in struct.iter_unpack("<I", memoryview(operation)[12:]):
                # Shape operands reference scalar constants, not literal dimensions.
                if dimension_id not in segment_data.integers:
                    break
                dimensions.append(segment_data.integers[dimension_id])
            else:
                segment_data.shapes[result_id] = tuple(dimensions)
    elif opcode == _OP_TYPE_TENSOR_ARM and word_count >= 3:
        # words: [header, tensor_type_id, element_type_id, rank_id?, shape_id?].
        # Rank and shape are optional references to constant instructions.
        _header, tensor_type_id, element_type_id, *shape_operands = words
        shape = None
        if word_count == 5:
            rank_id, shape_id = shape_operands
            candidate_shape = segment_data.shapes.get(shape_id)
            if candidate_shape is not None and segment_data.integers.get(
                rank_id
            ) == len(candidate_shape):
                shape = candidate_shape
        segment_data.tensor_shapes[tensor_type_id] = shape
        bit_width = segment_data.element_bit_widths.get(element_type_id)
        if (
            shape is not None
            and all(dimension > 0 for dimension in shape)
            and bit_width is not None
            and bit_width > 0
        ):
            segment_data.tensor_sizes[tensor_type_id] = (
                prod(shape) * bit_width + 7
            ) // 8

    if opcode in _TENSOR_VALUE_OPCODES and word_count >= 3:
        # words: [header, result_type_id, result_id, ...opcode-specific operands].
        _header, result_type_id, result_id, *_operands = words
        segment_data.value_types[result_id] = result_type_id
        segment_data.value_shapes[result_id] = segment_data.tensor_shapes.get(
            result_type_id
        )
        if result_type_id in segment_data.tensor_sizes:
            segment_data.value_sizes[result_id] = segment_data.tensor_sizes[
                result_type_id
            ]

    if collect_graph and opcode == _OP_GRAPH_INPUT_ARM and word_count >= 4:
        segment_data.graph_inputs.add(words[2])
    elif collect_graph and opcode == _OP_GRAPH_SET_OUTPUT_ARM and word_count >= 3:
        # words: [header, value_id, output_index_id, optional element_index_id].
        segment_data.graph_outputs.add(words[1])

    if opcode != _OP_EXT_INST or word_count < 5:
        return

    _header, _result_type_id, result_id, set_id, instruction, *_ = words
    if set_id not in segment_data.tosa_sets:
        return
    # TOSA operands are IDs. Read all of them, including those beyond the prefix
    # used for CONV2D, then discard non-TOSA producers after reading the segment.
    operands = struct.unpack_from(f"<{word_count - 5}I", operation, 20)
    segment_data.parents[result_id] = set(operands)
    if collect_graph:
        seen_operands: set[_SpirvId] = set()
        for operand_id in operands:
            if operand_id in seen_operands:
                segment_data.repeated_tosa_operands.add(operand_id)
            seen_operands.add(operand_id)
        _record_graph_operation(
            segment_data, operation, word_count, result_id, instruction
        )
    if word_count == 15:
        if instruction == _TOSA_CONV2D:
            _conv2d_callback(segment_idx, words, segment_data, out_advice)
            return
        elif instruction == _TOSA_DEPTHWISE_CONV2D:
            _depthwise_conv2d_callback(segment_idx, words, segment_data, out_advice)
            return

    if instruction == _TOSA_RESCALE and word_count > 10:
        segment_data.advice_predicates.add_rescale(words[10], result_id)


def _record_graph_operation(
    state: _SpirvSegmentState,
    operation: bytes,
    word_count: int,
    result_id: _SpirvId,
    instruction: int,
) -> None:
    """Record known TOSA data operands without following constant operands."""
    if instruction not in _UNARY_GRAPH_OPERANDS and instruction not in (
        _TOSA_ADD,
        _TOSA_CONCAT,
    ):
        return
    operands = struct.unpack_from(f"<{word_count - 5}I", operation, 20)
    unary = _UNARY_GRAPH_OPERANDS.get(instruction)
    if unary is not None:
        expected_count, data_index = unary
        if len(operands) != expected_count:
            return
        convolution = instruction in (_TOSA_CONV2D, _TOSA_DEPTHWISE_CONV2D)
        state.graph_ops[result_id] = _TosaGraphOperation(
            opcode=instruction,
            data_inputs=(operands[data_index],),
            attributes=tuple(
                value
                for index, value in enumerate(operands)
                if index != data_index and (not convolution or index not in (6, 7))
            ),
            weight_id=operands[6] if convolution else None,
        )
    elif instruction == _TOSA_ADD and len(operands) == 2:
        state.graph_ops[result_id] = _TosaGraphOperation(instruction, operands)
    elif instruction == _TOSA_CONCAT and len(operands) >= 3:
        state.graph_ops[result_id] = _TosaGraphOperation(
            instruction, operands[1:], (operands[0],)
        )


def _add_skip_connection_advice(
    segment_idx: int,
    state: _SpirvSegmentState,
    out_advice: list[NXAdviceRecord],
) -> None:
    """Report direct TOSA edges that also have an indirect path to the merge."""
    for op_id, parents in state.parents.items():
        if len(parents) < 2:
            continue
        for parent_id in sorted(parents):
            # Constants and metadata operands are not TOSA operations.
            if parent_id not in state.parents:
                continue
            # The bypassed parent's output stays live along the longer path.
            # Unknown sizes cannot establish that the threshold is exceeded.
            output_size = state.value_sizes.get(parent_id)
            if output_size is None or output_size <= _SKIP_CONNECTION_SIZE_THRESHOLD:
                continue
            # Walk backwards from the other inputs, not from the merge itself:
            # reaching parent_id proves that its direct edge bypasses a path.
            pending = list(parents - {parent_id})
            visited: set[int] = set()
            while pending:
                predecessor_id = pending.pop()
                if predecessor_id not in state.parents:
                    continue
                if predecessor_id == parent_id:
                    out_advice.append(
                        NXAdviceRecord(
                            id=(
                                f"advice/segment_{segment_idx}/spirv_{op_id}"
                                f"/skip_connection_{parent_id}"
                            ),
                            category="performance",
                            severity="info",
                            message=(
                                f"Skip connection detected from SPIR-V operation "
                                f"{parent_id} to {op_id}. "
                                f"Its output is {output_size} bytes (>128 KiB). "
                                "Large skip connections may cause poor cache "
                                "utilization."
                            ),
                            entity_id=schema.vgf_source_operator_id(segment_idx, op_id),
                        )
                    )
                    break
                if predecessor_id not in visited:
                    visited.add(predecessor_id)
                    pending.extend(state.parents[predecessor_id] - visited)


def _conv2d_callback(
    segment_idx: int,
    words: tuple[int, ...],
    state: _SpirvSegmentState,
    out_advice: list[NXAdviceRecord],
) -> None:
    """Append depth-alignment advice for a fifteen-word TOSA CONV2D instruction."""
    # CONV2D words: [header, result_type_id, result_id, set_id, instruction (=2),
    # pad_id, stride_id, dilation_id, acc_type_id, local_bound_id, input_id,
    # weight_id, bias_id, input_zp_id, weight_zp_id]. Weight is at index 11.
    (
        _header,
        _result_type_id,
        result_id,
        set_id,
        instruction,
        _pad_id,
        _stride_id,
        _dilation_id,
        _acc_type_id,
        _local_bound_id,
        input_id,
        weight_id,
        _bias_id,
        _input_zp_id,
        _weight_zp_id,
    ) = words
    if set_id not in state.tosa_sets or instruction != _TOSA_CONV2D:
        return
    weight_shape = state.value_shapes.get(weight_id)
    if (
        weight_shape is None
        or len(weight_shape) != 4
        or any(dimension <= 0 for dimension in weight_shape)
    ):
        return

    output_channels, kernel_height, kernel_width, input_channels = weight_shape
    is_direct_pair = state.advice_predicates.is_direct_depthwise3x3_to_conv1x1(
        input_id, kernel_height, kernel_width
    )
    kernel_size = kernel_height * kernel_width
    depth_factor = 8
    if kernel_size == 1:
        depth_factor = 64
    elif kernel_size < 4:
        depth_factor = 32
    elif kernel_size < 8:
        depth_factor = 16

    message = ""
    if input_channels % depth_factor != 0:
        message += f"Input depth (currently {input_channels}) should be a multiple of {depth_factor} for maximum hardware utilization. "
    if output_channels % depth_factor != 0:
        message += f"Output depth (currently {output_channels}) should be a multiple of {depth_factor} for maximum hardware utilization. "
    if is_direct_pair and output_channels < 64:
        message += "Detected a depthwise 3x3 convolution followed by a 1x1 convolution with fewer than 64 output channels. Opt for a normal 3x3 convolution. "
    message = message.strip()

    if message:
        advice_id = f"advice/segment_{segment_idx}/spirv_{result_id}"
        out_advice.append(
            NXAdviceRecord(
                id=advice_id,
                category="performance",
                severity="info",
                message=message,
                entity_id=schema.vgf_source_operator_id(segment_idx, result_id),
            )
        )


def _depthwise_conv2d_callback(
    segment_idx: int,
    words: tuple[int, ...],
    state: _SpirvSegmentState,
    out_advice: list[NXAdviceRecord],
) -> None:
    """Suggest regular CONV2D for depthwise convolutions with input depth below four."""
    # DEPTHWISE_CONV2D uses the same operands as CONV2D, but its weight shape
    # is [KH, KW, C, M], where C is input depth and M is the channel multiplier.
    (
        _header,
        _result_type_id,
        result_id,
        set_id,
        instruction,
        _pad_id,
        _stride_id,
        _dilation_id,
        _acc_type_id,
        _local_bound_id,
        _input_id,
        weight_id,
        _bias_id,
        _input_zp_id,
        _weight_zp_id,
    ) = words
    if set_id not in state.tosa_sets or instruction != _TOSA_DEPTHWISE_CONV2D:
        return
    weight_shape = state.value_shapes.get(weight_id)
    if weight_shape is None or len(weight_shape) != 4:
        return
    kernel_height, kernel_width, input_depth, _channel_multiplier = weight_shape
    if (kernel_height, kernel_width) == (3, 3):
        state.advice_predicates.add_depthwise3x3(result_id)

    if not 0 < input_depth < 4:
        return
    out_advice.append(
        NXAdviceRecord(
            id=f"advice/segment_{segment_idx}/spirv_{result_id}",
            category="performance",
            severity="info",
            message=(
                "Using depthwise convolution on shallow feature maps. Consider using regular CONV2D for maximum hardware utilization."
            ),
            entity_id=schema.vgf_source_operator_id(segment_idx, result_id),
        )
    )


def _branch_signature(
    state: _SpirvSegmentState, branch: tuple[_SpirvId, ...]
) -> tuple[tuple[object, ...], ...] | None:
    """Describe one path without requiring identical learned weights."""
    signature: list[tuple[object, ...]] = []
    for op_id in branch:
        graph_op = state.graph_ops[op_id]
        shape = state.value_shapes.get(op_id)
        result_type = state.value_types.get(op_id)
        if shape is None or result_type is None:
            return None
        weight_shape = None
        weight_type = None
        if graph_op.weight_id is not None:
            weight_shape = state.value_shapes.get(graph_op.weight_id)
            weight_type = state.value_types.get(graph_op.weight_id)
            if weight_shape is None or weight_type is None:
                return None
        attributes = tuple(
            ("integer", state.integers[value_id])
            if value_id in state.integers
            else ("float", *state.floats[value_id])
            if value_id in state.floats
            else ("array", state.shapes[value_id])
            if value_id in state.shapes
            else ("id", value_id)
            for value_id in graph_op.attributes
        )
        signature.append(
            (graph_op.opcode, shape, result_type, weight_shape, weight_type, attributes)
        )
    return tuple(signature)


def _path_to_join(
    fork_id: _SpirvId,
    child_id: _SpirvId,
    state: _SpirvSegmentState,
    consumers: dict[_SpirvId, set[_SpirvId]],
) -> tuple[_SpirvId, tuple[_SpirvId, ...]] | None:
    """Follow an unambiguous unary path from a fork to an ADD or CONCAT."""
    previous = fork_id
    current = child_id
    path: list[_SpirvId] = []
    visited = {fork_id}
    while current not in visited:
        visited.add(current)
        graph_op = state.graph_ops.get(current)
        if graph_op is None or graph_op.opcode not in _UNARY_GRAPH_OPERANDS:
            return None
        if graph_op.data_inputs != (previous,):
            return None
        path.append(current)
        if current in state.repeated_tosa_operands or current in state.graph_outputs:
            return None
        next_ops = consumers.get(current, set())
        if len(next_ops) != 1:
            return None
        next_id = next(iter(next_ops))
        next_op = state.graph_ops.get(next_id)
        if next_op is None:
            return None
        if next_op.opcode in (_TOSA_ADD, _TOSA_CONCAT):
            if current not in next_op.data_inputs:
                return None
            return next_id, tuple(path)
        previous, current = current, next_id
    return None


def _detect_segment_parallel_branches(
    segment_index: int, state: _SpirvSegmentState
) -> list[ParallelBranchMatch]:
    """Group equal path signatures that leave the same fork and reach a join."""
    consumers: dict[_SpirvId, set[_SpirvId]] = {}
    # Every TOSA tensor use counts, even when it is a parsed operation's weight
    # or bias. The path walker still follows only supported data-input edges.
    for op_id, operands in state.parents.items():
        for input_id in operands:
            if input_id in state.parents or input_id in state.graph_inputs:
                consumers.setdefault(input_id, set()).add(op_id)

    matches: list[ParallelBranchMatch] = []
    for fork_id, children in sorted(consumers.items()):
        if len(children) < 2:
            continue
        groups: dict[
            tuple[_SpirvId, tuple[tuple[object, ...], ...]],
            list[tuple[_SpirvId, ...]],
        ] = {}
        for child_id in sorted(children):
            path = _path_to_join(fork_id, child_id, state, consumers)
            if path is None:
                continue
            join_id, branch = path
            signature = _branch_signature(state, branch)
            if signature is not None:
                groups.setdefault((join_id, signature), []).append(branch)
        for (join_id, _signature), branches in groups.items():
            if len(branches) >= 2:
                matches.append(
                    ParallelBranchMatch(
                        segment_index, fork_id, join_id, tuple(branches)
                    )
                )
    return matches


def _collect_segment_states(
    vgf_path: Path,
    advice: list[NXAdviceRecord],
    instructions: Path | None,
    *,
    collect_graph: bool = False,
) -> dict[int, _SpirvSegmentState]:
    """Parse instructions once per segment for static graph analysis."""
    segment_state: dict[int, _SpirvSegmentState] = {}
    callback = partial(
        _spirv_op_callback,
        out_advice=advice,
        segment_state=segment_state,
        collect_graph=collect_graph,
    )
    if instructions is None:
        for_each_vgf_op(vgf_path, callback)
    else:
        for_each_collected_instruction(instructions, callback)
    return segment_state


def detect_similar_parallel_branches(
    vgf_path: Path, *, instructions: Path | None = None
) -> list[ParallelBranchMatch]:
    """Find shaped unary paths with one TOSA fork and an ADD/CONCAT join."""
    states = _collect_segment_states(vgf_path, [], instructions, collect_graph=True)
    return [
        match
        for segment_index, state in states.items()
        for match in _detect_segment_parallel_branches(segment_index, state)
    ]


def _add_parallel_branch_advice(
    segment_index: int,
    state: _SpirvSegmentState,
    advice: list[NXAdviceRecord],
) -> None:
    """Recommend reviewing matched regions without assuming equivalent weights."""
    for match in _detect_segment_parallel_branches(segment_index, state):
        operation_ids = (
            ((match.fork_id,) if match.fork_id in state.parents else ())
            + tuple(op_id for branch in match.branches for op_id in branch)
            + (match.join_id,)
        )
        advice.append(
            NXAdviceRecord(
                id=(
                    f"advice/segment_{segment_index}/parallel_branches/"
                    f"{match.fork_id}_{match.join_id}_{match.branches[0][0]}"
                ),
                category="performance",
                severity="info",
                message=(
                    f"{len(match.branches)} structurally similar branches converge "
                    f"at operation {match.join_id}. Review whether shared work or "
                    "an equivalent consolidated operation can replace them while "
                    "preserving each branch's weights, quantization, and outputs. "
                    "Check model accuracy and compare GCPE estimates before adopting "
                    "a change; structural similarity alone does not establish a "
                    "performance gain."
                ),
                affected_entity_ids=tuple(
                    schema.vgf_source_operator_id(segment_index, op_id)
                    for op_id in operation_ids
                ),
                structural_join_entity_id=schema.vgf_source_operator_id(
                    segment_index, match.join_id
                ),
            )
        )


def add_vgf_performance_advice(
    vgf_path: Path,
    advice: list[NXAdviceRecord],
    *,
    instructions: Path | None = None,
) -> None:
    """Apply frontend advice rules to local or collected model instructions."""
    segment_state = _collect_segment_states(
        vgf_path, advice, instructions, collect_graph=True
    )
    for segment_idx, state in segment_state.items():
        _add_skip_connection_advice(segment_idx, state, advice)
        _add_parallel_branch_advice(segment_idx, state, advice)


def add_dram_traffic_advice(
    chains: dict[str, NXOperatorPerformanceStats],
    *,
    coverage_percent: int = 50,
    warning_percent: int = 40,
) -> list[NXAdviceRecord]:
    """Report NX chains covering the configured share of estimated DRAM traffic."""
    positive: list[tuple[str, int, int, int]] = []
    for chain_id, stats in chains.items():
        dram = stats.memory.get("DRAM")
        if not isinstance(dram, dict):
            continue
        read = dram.get("readBytes", 0)
        write = dram.get("writeBytes", 0)
        if not all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
            for value in (read, write)
        ):
            continue
        if read + write == 0:
            continue
        cycles = dram.get("trafficCycles", 0)
        positive.append((chain_id, read, write, cycles))

    positive.sort(key=lambda item: (-(item[1] + item[2]), item[0]))
    if not positive:
        return []
    total_bytes = sum(read + write for _, read, write, _ in positive)
    selected = []
    selected_bytes = 0
    cutoff_bytes = 0
    for item in positive:
        traffic_bytes = item[1] + item[2]
        if (
            100 * selected_bytes >= coverage_percent * total_bytes
            and traffic_bytes < cutoff_bytes
        ):
            break
        selected.append(item)
        selected_bytes += traffic_bytes
        cutoff_bytes = traffic_bytes
    warning_leader = (
        len(positive) > 1
        and positive[0][1] + positive[0][2] > positive[1][1] + positive[1][2]
        and 100 * (positive[0][1] + positive[0][2]) >= warning_percent * total_bytes
    )
    summary_message = (
        f"The top {len(selected)} of {len(positive)} NX chains account for "
        f"{100 * selected_bytes / total_bytes:.1f}% of estimated NX chain "
        "DRAM traffic."
    )
    records = [
        NXAdviceRecord(
            id="advice/memory/nx_dram_concentration",
            category="performance",
            severity="info",
            message=summary_message,
            affected_entity_ids=tuple(item[0] for item in selected),
        )
    ]
    for index, (chain_id, read, write, cycles) in enumerate(selected):
        if read >= 2 * write:
            suggestion = "DRAM reads dominate; inspect weight and activation reuse."
        elif 5 * write >= 4 * read:
            if write > read:
                difference = f"DRAM writes exceed reads by {write - read} bytes"
            elif write < read:
                difference = f"DRAM writes are {read - write} bytes below reads"
            else:
                difference = "DRAM writes equal reads"
            suggestion = f"{difference}; inspect output and intermediate tensor sizes."
        else:
            suggestion = "Inspect data movement around this chain."
        records.append(
            NXAdviceRecord(
                id=f"advice/memory/{chain_id}/dram_hotspot",
                category="performance",
                severity="warning" if index == 0 and warning_leader else "info",
                message=(
                    f"Chain {chain_id} accounts for "
                    f"{100 * (read + write) / total_bytes:.1f}% of estimated "
                    "NX chain DRAM traffic. GCPE estimated "
                    f"DRAM traffic for this chain: {read} read bytes, "
                    f"{write} write bytes, {cycles} traffic cycles. {suggestion}"
                ),
                entity_id=chain_id,
            )
        )
    return records
