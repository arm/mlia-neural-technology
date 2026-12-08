# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Tests for VGF performance advice."""

import struct
from pathlib import Path
from unittest.mock import patch

import pytest

from mlia.backend.nx_performance_estimator.advice import (
    NXAdviceRecord,
    _add_skip_connection_advice,
    _conv2d_callback,
    _spirv_op_callback,
    _SpirvSegmentState,
    add_vgf_performance_advice,
    detect_similar_parallel_branches,
)


@pytest.mark.parametrize("segments", [[], [0], [0, 0, 1]])
def test_performance_advice(segments: list[int]) -> None:
    """Use extended-instruction result IDs and ignore non-operation metadata."""
    path = Path("model.vgf")
    existing = NXAdviceRecord("existing", "performance", "info", "Existing advice")
    assert existing.entity_id is None
    advice = [existing]

    def visit(vgf_path, callback):
        assert vgf_path == path
        for index, segment in enumerate(segments):
            callback(segment, struct.pack("<I", 1 << 16))  # OpNop has no result ID.
            callback(segment, struct.pack("<3I", (3 << 16) | 5, 123, 0))  # OpName
            callback(segment, struct.pack("<5I", (5 << 16) | 12, 1, 449 + index, 10, 6))
            # Import TOSA and define weights with shape [64, 1, 1, 32].
            name = b"TOSA.001000.1\0\0\0"
            callback(segment, struct.pack("<2I", (6 << 16) | 11, 10) + name)
            instructions = [
                ((4 << 16) | 21, 2, 32, 0),  # OpTypeInt
                ((4 << 16) | 43, 2, 3, 4),  # Rank
                ((4 << 16) | 43, 2, 4, 64),  # Output depth
                ((4 << 16) | 43, 2, 5, 1),  # Kernel dimensions
                ((4 << 16) | 43, 2, 6, 32),  # Input depth
                ((4 << 16) | 28, 7, 2, 3),  # Integer array of rank dimensions
                ((7 << 16) | 44, 7, 8, 4, 5, 5, 6),  # Shape
                ((5 << 16) | 4163, 9, 2, 3, 8),  # OpTypeTensorARM
                ((3 << 16) | 46, 9, 50),  # Weight value
                ((15 << 16) | 12, 9, 449 + index, 10, 2, 0, 0, 0, 0, 0, 0, 50, 0, 0, 0),
            ]
            for words in instructions:
                callback(segment, struct.pack(f"<{len(words)}I", *words))

    with patch(
        "mlia.backend.nx_performance_estimator.advice.for_each_vgf_op",
        side_effect=visit,
    ):
        result = add_vgf_performance_advice(path, advice)

    assert result is None
    assert advice[0] is existing
    assert len(advice) == len(segments) + 1


@pytest.mark.parametrize(
    ("dimensions", "expected_message"),
    [
        ((1, 1, 64, 64), ""),
        (
            (1, 1, 32, 64),
            "Input depth (currently 32) should be a multiple of 64 "
            "for maximum hardware utilization.",
        ),
        (
            (1, 1, 64, 32),
            "Output depth (currently 32) should be a multiple of 64 "
            "for maximum hardware utilization.",
        ),
        (
            (1, 1, 32, 48),
            "Input depth (currently 32) should be a multiple of 64 "
            "for maximum hardware utilization. "
            "Output depth (currently 48) should be a multiple of 64 "
            "for maximum hardware utilization.",
        ),
        (
            (2, 1, 16, 32),
            "Input depth (currently 16) should be a multiple of 32 "
            "for maximum hardware utilization.",
        ),
        (
            (1, 3, 32, 16),
            "Output depth (currently 16) should be a multiple of 32 "
            "for maximum hardware utilization.",
        ),
        (
            (2, 2, 8, 16),
            "Input depth (currently 8) should be a multiple of 16 "
            "for maximum hardware utilization.",
        ),
        (
            (3, 2, 16, 8),
            "Output depth (currently 8) should be a multiple of 16 "
            "for maximum hardware utilization.",
        ),
        ((3, 2, 16, 32), ""),
        (
            (4, 2, 4, 8),
            "Input depth (currently 4) should be a multiple of 8 "
            "for maximum hardware utilization.",
        ),
        (
            (3, 3, 8, 4),
            "Output depth (currently 4) should be a multiple of 8 "
            "for maximum hardware utilization.",
        ),
        ((0, 3, 8, 8), ""),
        ((-1, 3, 8, 8), ""),
        ((3, -1, 8, 8), ""),
        ((3, 3, -1, 8), ""),
        ((3, 3, 8, -1), ""),
    ],
)
def test_conv2d_advice(
    dimensions: tuple[int, int, int, int], expected_message: str
) -> None:
    """Check depth-alignment advice for (kw, kh, in_depth, out_depth)."""
    kw, kh, in_depth, out_depth = dimensions
    state = _SpirvSegmentState(
        tosa_sets={10},
        value_shapes={50: (out_depth, kh, kw, in_depth)},
    )
    words = ((15 << 16) | 12, 1, 449, 10, 2, 0, 0, 0, 0, 0, 0, 50, 0, 0, 0)
    advice: list[NXAdviceRecord] = []

    _conv2d_callback(0, words, state, advice)

    assert [record.message for record in advice] == (
        [expected_message] if expected_message else []
    )


@pytest.mark.parametrize(
    ("parents", "output_size", "expected_count"),
    [
        pytest.param({1: set(), 2: {1}, 3: {1, 2}}, 131073, 1, id="skip-connection"),
        pytest.param(
            {1: {99}, 2: {1, 99}, 3: {1, 2, 99}},
            131073,
            1,
            id="skip-with-constant-operands",
        ),
        pytest.param(
            {1: {99}, 2: {1, 99}},
            131073,
            0,
            id="shared-constant-is-not-a-skip",
        ),
        pytest.param(
            {1: set(), 2: {1}, 3: {2}, 4: {1, 3}},
            131073,
            1,
            id="multi-hop-skip-connection",
        ),
        pytest.param({1: set(), 2: {1}, 3: {1, 2}}, 131072, 0, id="at-threshold"),
        pytest.param({1: set(), 2: {1}, 3: {1, 2}}, 131071, 0, id="below-threshold"),
        pytest.param({1: set(), 2: {1}, 3: {1, 2}}, None, 0, id="unknown-size"),
        pytest.param(
            {1: set(), 2: set(), 3: {1, 2}}, 131073, 0, id="independent-parents"
        ),
        pytest.param(
            {1: set(), 2: {1}, 3: {1}, 4: {2, 3}},
            131073,
            0,
            id="shared-ancestor-is-not-a-skip",
        ),
    ],
)
def test_skip_connection_advice(
    parents: dict[int, set[int]], output_size: int | None, expected_count: int
) -> None:
    """Report only large skip tensors, not independent or parallel branches."""
    state = _SpirvSegmentState(
        parents={op_id: set(inputs) for op_id, inputs in parents.items()},
        value_sizes=(
            {op_id: output_size for op_id in parents} if output_size is not None else {}
        ),
    )
    advice: list[NXAdviceRecord] = []

    if output_size is not None:
        state.value_sizes[99] = output_size  # Large constant, not a TOSA result.
    _add_skip_connection_advice(0, state, advice)

    assert state.parents == parents
    assert len(advice) == expected_count
    for record in advice:
        assert "poor cache utilization" in record.message
        assert f"{output_size} bytes" in record.message


@pytest.mark.parametrize(
    ("weight_shape", "expected_count"),
    [
        pytest.param((3, 3, 1, 8), 1, id="depth-1-multiplier-8"),
        pytest.param((3, 3, 2, 1), 1, id="depth-2"),
        pytest.param((3, 3, 3, 1), 1, id="depth-3"),
        pytest.param((3, 3, 4, 1), 0, id="depth-at-threshold"),
        pytest.param((3, 3, 8, 1), 0, id="depth-above-threshold"),
        pytest.param((3, 3, 0, 1), 0, id="zero-depth"),
        pytest.param((3, 3, -1, 1), 0, id="dynamic-depth"),
        pytest.param(None, 0, id="unknown-shape"),
        pytest.param((3, 3, 3), 0, id="invalid-rank"),
    ],
)
def test_depthwise_conv2d_advice(
    weight_shape: tuple[int, ...] | None, expected_count: int
) -> None:
    """Recommend regular CONV2D only for known input depths from one to three."""
    state = _SpirvSegmentState(tosa_sets={10}, value_shapes={50: weight_shape})
    # DEPTHWISE_CONV2D uses instruction 4 and weight operand 50.
    words = ((15 << 16) | 12, 1, 449, 10, 4, 0, 0, 0, 0, 0, 0, 50, 0, 0, 0)
    advice: list[NXAdviceRecord] = []

    _spirv_op_callback(0, struct.pack("<15I", *words), advice, {0: state})

    assert len(advice) == expected_count
    for record in advice:
        assert "Consider using regular CONV2D" in record.message
        assert record.entity_id == "source_operator/segment_0/spirv-449"


@pytest.mark.parametrize(
    ("depthwise_shape", "conv_shape", "expected"),
    [
        ((3, 3, 16, 1), (16, 1, 1, 16), True),
        ((5, 5, 16, 1), (16, 1, 1, 16), False),
        ((3, 3, 16, 1), (16, 1, 2, 16), False),
        (None, (16, 1, 1, 16), False),
    ],
)
def test_depthwise_pointwise_advice_requires_kernel_shapes(
    depthwise_shape: tuple[int, ...] | None,
    conv_shape: tuple[int, ...],
    expected: bool,
) -> None:
    """Only a 3x3 depthwise feeding a 1x1 convolution qualifies."""
    state = _SpirvSegmentState(
        tosa_sets={10}, value_shapes={50: depthwise_shape, 51: conv_shape}
    )
    advice: list[NXAdviceRecord] = []
    for words in (
        ((15 << 16) | 12, 1, 449, 10, 4, 0, 0, 0, 0, 0, 100, 50, 0, 0, 0),
        ((15 << 16) | 12, 1, 450, 10, 2, 0, 0, 0, 0, 0, 449, 51, 0, 0, 0),
    ):
        _spirv_op_callback(0, struct.pack("<15I", *words), advice, {0: state})
    matches = [
        record for record in advice if "Detected a depthwise 3x3" in record.message
    ]
    assert len(matches) == int(expected)


@pytest.mark.parametrize(
    ("intervening", "conv_segment", "conv_input", "expected"),
    [
        ("metadata", 0, 449, True),
        ("unrelated_add", 0, 449, True),
        ("consumed_add", 0, 451, False),
        ("metadata", 1, 449, False),
    ],
)
def test_depthwise_pointwise_advice_uses_connected_ids_in_same_segment(
    intervening: str, conv_segment: int, conv_input: int, expected: bool
) -> None:
    """Metadata and unrelated operations preserve edges; segment IDs stay local."""
    segments = {
        0: _SpirvSegmentState(
            tosa_sets={10}, value_shapes={50: (3, 3, 16, 1), 51: (16, 1, 1, 16)}
        ),
        1: _SpirvSegmentState(tosa_sets={10}, value_shapes={51: (16, 1, 1, 16)}),
    }
    advice: list[NXAdviceRecord] = []

    def visit(segment: int, words: tuple[int, ...]) -> None:
        _spirv_op_callback(
            segment,
            struct.pack(f"<{len(words)}I", *words),
            advice,
            segments,
        )

    depthwise = ((15 << 16) | 12, 1, 449, 10, 4, 0, 0, 0, 0, 0, 100, 50, 0, 0, 0)
    visit(0, depthwise)
    if intervening == "metadata":
        visit(0, ((3 << 16) | 5, 449, 0))  # SPIR-V OpName.
    else:
        visit(0, ((6 << 16) | 12, 1, 451, 10, 1, 449))  # TOSA ADD.
    conv = ((15 << 16) | 12, 1, 450, 10, 2, 0, 0, 0, 0, 0, conv_input, 51, 0, 0, 0)
    visit(conv_segment, conv)

    matches = [
        record for record in advice if "Detected a depthwise 3x3" in record.message
    ]
    assert len(matches) == int(expected)
    if expected:
        assert matches[0].entity_id == "source_operator/segment_0/spirv-450"


@pytest.mark.parametrize(
    ("intervening", "middle_input", "conv_input", "output_channels", "expected"),
    [
        (None, 0, 449, 16, True),
        ("rescale", 449, 450, 16, True),
        ("rescale_chain", 449, 452, 16, True),
        ("rescale", 999, 450, 16, False),
        ("rescale", 449, 999, 16, False),
        ("add", 449, 450, 16, False),
        ("short_rescale", 449, 450, 16, False),
        ("rescale", 449, 450, 63, True),
        ("rescale", 449, 450, 64, False),
    ],
)
def test_depthwise_to_pointwise_advice_follows_connected_rescale(
    intervening: str | None,
    middle_input: int,
    conv_input: int,
    output_channels: int,
    expected: bool,
) -> None:
    """Only a connected depthwise path through RESCALE qualifies for advice."""
    segments = {
        0: _SpirvSegmentState(
            tosa_sets={10},
            value_shapes={50: (3, 3, 16, 1), 51: (output_channels, 1, 1, 16)},
        )
    }
    advice: list[NXAdviceRecord] = []

    def visit(words: tuple[int, ...]) -> None:
        _spirv_op_callback(0, struct.pack(f"<{len(words)}I", *words), advice, segments)

    visit(((15 << 16) | 12, 1, 449, 10, 4, 0, 0, 0, 0, 0, 100, 50, 0, 0, 0))
    if intervening in ("rescale", "rescale_chain"):
        visit(
            ((15 << 16) | 12, 1, 450, 10, 65, 0, 0, 0, 0, 0, middle_input, 0, 0, 0, 0)
        )
        if intervening == "rescale_chain":
            visit(((15 << 16) | 12, 1, 452, 10, 65, 0, 0, 0, 0, 0, 450, 0, 0, 0, 0))
    elif intervening == "add":
        visit(((6 << 16) | 12, 1, 450, 10, 1, middle_input))
    elif intervening == "short_rescale":
        visit(((6 << 16) | 12, 1, 450, 10, 65, middle_input))
    visit(((15 << 16) | 12, 1, 451, 10, 2, 0, 0, 0, 0, 0, conv_input, 51, 0, 0, 0))

    matches = [
        record for record in advice if "Detected a depthwise 3x3" in record.message
    ]
    assert len(matches) == int(expected)
    if expected:
        assert matches[0].entity_id == "source_operator/segment_0/spirv-451"


def test_depthwise_pointwise_advice_covers_multiple_consumers() -> None:
    """A depthwise result can feed a direct CONV2D and a RESCALE branch."""
    state = _SpirvSegmentState(
        tosa_sets={10}, value_shapes={50: (3, 3, 16, 1), 51: (16, 1, 1, 16)}
    )
    advice: list[NXAdviceRecord] = []
    instructions = (
        ((15 << 16) | 12, 1, 449, 10, 4, 0, 0, 0, 0, 0, 100, 50, 0, 0, 0),
        ((15 << 16) | 12, 1, 450, 10, 2, 0, 0, 0, 0, 0, 449, 51, 0, 0, 0),
        ((15 << 16) | 12, 1, 451, 10, 65, 0, 0, 0, 0, 0, 449, 0, 0, 0, 0),
        ((15 << 16) | 12, 1, 452, 10, 2, 0, 0, 0, 0, 0, 451, 51, 0, 0, 0),
    )
    for words in instructions:
        _spirv_op_callback(0, struct.pack("<15I", *words), advice, {0: state})

    matches = [
        record for record in advice if "Detected a depthwise 3x3" in record.message
    ]
    assert [record.entity_id for record in matches] == [
        "source_operator/segment_0/spirv-450",
        "source_operator/segment_0/spirv-452",
    ]


def _parallel_graph_instructions(
    *,
    second_branch_op: int = 10,
    second_branch_shape: int = 9,
    second_clamp_limit: int = 5,
    join_op: int = 54,
    join_inputs: tuple[int, ...] = (111, 121),
) -> list[bytes]:
    """Build a shaped fork, two unary paths, and one join."""
    instructions = [
        struct.pack("<2I", (6 << 16) | 11, 10) + b"TOSA.001000.1\0\0\0",
        struct.pack("<4I", (4 << 16) | 21, 2, 32, 0),
        struct.pack("<4I", (4 << 16) | 43, 2, 3, 2),
        struct.pack("<4I", (4 << 16) | 43, 2, 4, 1),
        struct.pack("<4I", (4 << 16) | 43, 2, 5, 4),
        struct.pack("<4I", (4 << 16) | 43, 2, 6, 8),
        struct.pack("<4I", (4 << 16) | 28, 7, 2, 3),
        struct.pack("<5I", (5 << 16) | 44, 7, 8, 4, 5),
        struct.pack("<5I", (5 << 16) | 44, 7, 18, 4, 6),
        struct.pack("<5I", (5 << 16) | 4163, 9, 2, 3, 8),
        struct.pack("<5I", (5 << 16) | 4163, 19, 2, 3, 18),
    ]

    def tosa(result: int, instruction: int, *operands: int, type_id: int = 9) -> bytes:
        words = (0, type_id, result, 10, instruction, *operands)
        return struct.pack(f"<{len(words)}I", (len(words) << 16) | 12, *words[1:])

    instructions.extend(
        [
            tosa(100, 64, 900),  # Source CAST; 900 is an external input.
            tosa(110, 64, 100),
            tosa(120, 64, 100, type_id=second_branch_shape),
            tosa(111, 10, 4, 5, 4, 110),
            tosa(
                121,
                second_branch_op,
                *(
                    (120,)
                    if second_branch_op == 12
                    else (4, second_clamp_limit, 4, 120)
                ),
            ),
            tosa(130, join_op, *((4, *join_inputs) if join_op == 54 else join_inputs)),
        ]
    )
    return instructions


def _detect_parallel_graph(instructions: list[bytes], *, second_segment: bool = False):
    def visit(_path: Path, callback):
        for index, instruction in enumerate(instructions):
            segment = 1 if second_segment and index >= len(instructions) - 3 else 0
            callback(segment, instruction)

    with patch(
        "mlia.backend.nx_performance_estimator.advice.for_each_vgf_op",
        side_effect=visit,
    ):
        return detect_similar_parallel_branches(Path("model.vgf"))


def test_detect_similar_parallel_branches_returns_complete_region() -> None:
    """A matching pair reports the fork, join, and operations on both paths."""
    matches = _detect_parallel_graph(_parallel_graph_instructions())

    assert len(matches) == 1
    assert matches[0].segment_index == 0
    assert matches[0].fork_id == 100
    assert matches[0].join_id == 130
    assert matches[0].branches == ((110, 111), (120, 121))


def test_parallel_branches_accept_unparsed_tosa_fork() -> None:
    """A TOSA producer outside the branch opcode list can still fork paths."""
    instructions = _parallel_graph_instructions()
    # The fork is a TOSA operation whose operands the branch matcher does not parse.
    instructions[11] = struct.pack("<6I", (6 << 16) | 12, 9, 100, 10, 1, 900)
    advice: list[NXAdviceRecord] = []

    def visit(_path: Path, callback) -> None:
        for instruction in instructions:
            callback(0, instruction)

    with patch(
        "mlia.backend.nx_performance_estimator.advice.for_each_vgf_op",
        side_effect=visit,
    ):
        matches = detect_similar_parallel_branches(Path("model.vgf"))
        add_vgf_performance_advice(Path("model.vgf"), advice)

    assert [(match.fork_id, match.branches) for match in matches] == [
        (100, ((110, 111), (120, 121)))
    ]
    parallel = [item for item in advice if "parallel_branches" in item.id]
    assert len(parallel) == 1
    assert parallel[0].affected_entity_ids == tuple(
        f"source_operator/segment_0/spirv-{op_id}"
        for op_id in (100, 110, 111, 120, 121, 130)
    )


def test_parallel_branch_advice_links_complete_region() -> None:
    """One matched region produces conditional advice with every operation linked."""
    instructions = _parallel_graph_instructions()
    advice: list[NXAdviceRecord] = []

    def visit(_path: Path, callback) -> None:
        for instruction in instructions:
            callback(0, instruction)

    with patch(
        "mlia.backend.nx_performance_estimator.advice.for_each_vgf_op",
        side_effect=visit,
    ) as visitor:
        add_vgf_performance_advice(Path("model.vgf"), advice)

    parallel = [item for item in advice if "parallel_branches" in item.id]
    assert len(parallel) == 1
    assert parallel[0].id == "advice/segment_0/parallel_branches/100_130_110"
    assert parallel[0].category == "performance"
    assert parallel[0].severity == "info"
    assert parallel[0].affected_entity_ids == tuple(
        f"source_operator/segment_0/spirv-{op_id}"
        for op_id in (100, 110, 111, 120, 121, 130)
    )
    assert parallel[0].structural_join_entity_id == (
        "source_operator/segment_0/spirv-130"
    )
    assert "preserving each branch's weights" in parallel[0].message
    assert "compare GCPE estimates" in parallel[0].message
    assert "does not establish a performance gain" in parallel[0].message
    visitor.assert_called_once()


def test_parallel_branch_advice_omits_graph_input_and_nonmatches() -> None:
    """Graph inputs have no source operation; different paths produce no advice."""
    instructions = _parallel_graph_instructions()
    instructions[11] = struct.pack("<4I", (4 << 16) | 4184, 9, 100, 4)
    advice: list[NXAdviceRecord] = []

    def visit(_path: Path, callback) -> None:
        for instruction in instructions:
            callback(0, instruction)

    with patch(
        "mlia.backend.nx_performance_estimator.advice.for_each_vgf_op",
        side_effect=visit,
    ):
        add_vgf_performance_advice(Path("model.vgf"), advice)
    parallel = [item for item in advice if "parallel_branches" in item.id]
    assert len(parallel) == 1
    assert all("spirv-100" not in item for item in parallel[0].affected_entity_ids)

    instructions = _parallel_graph_instructions(second_branch_op=12)
    advice.clear()
    with patch(
        "mlia.backend.nx_performance_estimator.advice.for_each_vgf_op",
        side_effect=visit,
    ):
        add_vgf_performance_advice(Path("model.vgf"), advice)
    assert not any("parallel_branches" in item.id for item in advice)


def test_detect_similar_parallel_branches_from_collected_instructions(
    tmp_path: Path,
) -> None:
    """The detector also accepts instructions collected from a prepared VGF."""
    instructions = tmp_path / "instructions.spv"
    instructions.write_bytes(b"".join(_parallel_graph_instructions()))

    matches = detect_similar_parallel_branches(
        Path("model.vgf"), instructions=instructions
    )

    assert len(matches) == 1
    assert matches[0].branches == ((110, 111), (120, 121))


def test_detect_similar_parallel_branches_from_graph_input() -> None:
    """A VGF graph input can be the shared source of both paths."""
    instructions = _parallel_graph_instructions()
    instructions[11] = struct.pack("<4I", (4 << 16) | 4184, 9, 100, 4)

    matches = _detect_parallel_graph(instructions)

    assert len(matches) == 1
    assert matches[0].fork_id == 100
    assert matches[0].branches == ((110, 111), (120, 121))


def test_detect_similar_parallel_branches_at_add_join() -> None:
    """ADD can join the same two independently computed paths."""
    matches = _detect_parallel_graph(_parallel_graph_instructions(join_op=14))

    assert len(matches) == 1
    assert matches[0].join_id == 130
    assert matches[0].branches == ((110, 111), (120, 121))


def test_detect_similar_parallel_branches_groups_three_paths() -> None:
    """A multi-input CONCAT produces one region for all similar paths."""
    instructions = _parallel_graph_instructions()
    instructions[-1:-1] = [
        struct.pack("<6I", (6 << 16) | 12, 9, 125, 10, 64, 100),
        struct.pack("<9I", (9 << 16) | 12, 9, 131, 10, 10, 4, 5, 4, 125),
    ]
    instructions[-1] = struct.pack(
        "<9I", (9 << 16) | 12, 9, 130, 10, 54, 4, 111, 121, 131
    )

    matches = _detect_parallel_graph(instructions)

    assert len(matches) == 1
    assert matches[0].branches == ((110, 111), (120, 121), (125, 131))


def test_detect_similar_parallel_branches_compares_attribute_values() -> None:
    """Separate scalar IDs with equal values describe the same CLAMP operation."""
    instructions = _parallel_graph_instructions(second_clamp_limit=40)
    instructions.insert(11, struct.pack("<4I", (4 << 16) | 43, 2, 40, 4))

    matches = _detect_parallel_graph(instructions)

    assert len(matches) == 1
    assert matches[0].branches == ((110, 111), (120, 121))


@pytest.mark.parametrize("width", [32, 64])
def test_detect_similar_parallel_branches_compares_float_limits(width: int) -> None:
    """Equal floating-point CLAMP limits match despite distinct constant IDs."""
    instructions = _parallel_graph_instructions()
    instructions[14] = struct.pack("<9I", (9 << 16) | 12, 9, 111, 10, 10, 40, 5, 4, 110)
    instructions[15] = struct.pack("<9I", (9 << 16) | 12, 9, 121, 10, 10, 41, 5, 4, 120)
    literal = struct.pack("<f" if width == 32 else "<d", 1.25)
    instructions[11:11] = [
        struct.pack("<3I", (3 << 16) | 22, 22, width),
        struct.pack("<3I", ((3 + len(literal) // 4) << 16) | 43, 22, 40) + literal,
        struct.pack("<3I", ((3 + len(literal) // 4) << 16) | 43, 22, 41) + literal,
    ]

    matches = _detect_parallel_graph(instructions)

    assert len(matches) == 1
    assert matches[0].branches == ((110, 111), (120, 121))


def test_detect_similar_parallel_branches_rejects_different_float_limits() -> None:
    """Different floating-point CLAMP limits must not match."""
    instructions = _parallel_graph_instructions()
    instructions[14] = struct.pack("<9I", (9 << 16) | 12, 9, 111, 10, 10, 40, 5, 4, 110)
    instructions[15] = struct.pack("<9I", (9 << 16) | 12, 9, 121, 10, 10, 41, 5, 4, 120)
    instructions[11:11] = [
        struct.pack("<3I", (3 << 16) | 22, 22, 32),
        struct.pack("<3If", (4 << 16) | 43, 22, 40, 1.25),
        struct.pack("<3If", (4 << 16) | 43, 22, 41, 1.5),
    ]

    assert _detect_parallel_graph(instructions) == []


@pytest.mark.parametrize("extra_input", [110, 111, 100])
def test_detect_similar_parallel_branches_counts_unparsed_consumers(
    extra_input: int,
) -> None:
    """An unparsed TOSA use of a branch result invalidates its simple path."""
    instructions = _parallel_graph_instructions()
    instructions.insert(
        -1,
        struct.pack("<6I", (6 << 16) | 12, 9, 140, 10, 12, extra_input),
    )

    matches = _detect_parallel_graph(instructions)

    assert len(matches) == (1 if extra_input == 100 else 0)


@pytest.mark.parametrize("branch_result", [110, 111])
@pytest.mark.parametrize("tensor_role", ["weight", "bias"])
def test_detect_similar_parallel_branches_counts_parsed_tensor_uses(
    branch_result: int, tensor_role: str
) -> None:
    """A CONV2D weight or bias use invalidates a single-use branch path."""
    instructions = _parallel_graph_instructions()
    weight_id = branch_result if tensor_role == "weight" else 900
    bias_id = branch_result if tensor_role == "bias" else 900
    instructions.insert(
        -1,
        struct.pack(
            "<15I",
            (15 << 16) | 12,
            9,
            140,
            10,
            2,
            0,
            0,
            0,
            0,
            0,
            900,
            weight_id,
            bias_id,
            0,
            0,
        ),
    )

    assert _detect_parallel_graph(instructions) == []


def test_detect_similar_parallel_branches_counts_repeated_join_input() -> None:
    """One CONCAT using a branch result twice gives that result two uses."""
    instructions = _parallel_graph_instructions(join_inputs=(111, 111, 121))

    assert _detect_parallel_graph(instructions) == []


@pytest.mark.parametrize("exported_id", [110, 111, 100, 130])
def test_detect_similar_parallel_branches_counts_graph_output_use(
    exported_id: int,
) -> None:
    """Exporting a branch result invalidates its single-use path."""
    instructions = _parallel_graph_instructions()
    instructions.insert(11, struct.pack("<4I", (4 << 16) | 43, 2, 40, 0))
    # OpGraphSetOutputARM: Value ID, OutputIndex constant ID.
    instructions.append(struct.pack("<3I", (3 << 16) | 4185, exported_id, 40))

    matches = _detect_parallel_graph(instructions)

    assert len(matches) == (0 if exported_id in (110, 111) else 1)


def test_detect_similar_parallel_branches_checks_result_types() -> None:
    """Equal shapes with different tensor element types do not match."""
    instructions = _parallel_graph_instructions()
    instructions[11:11] = [
        struct.pack("<3I", (3 << 16) | 22, 22, 32),
        struct.pack("<5I", (5 << 16) | 4163, 29, 22, 3, 8),
    ]
    for index, instruction in enumerate(instructions):
        words = list(struct.unpack(f"<{len(instruction) // 4}I", instruction))
        if words[0] & 0xFFFF == 12 and words[2] in (120, 121):
            words[1] = 29
            instructions[index] = struct.pack(f"<{len(words)}I", *words)

    assert _detect_parallel_graph(instructions) == []


def test_detect_similar_parallel_convolutions_with_different_weights() -> None:
    """Different learned weight IDs can still have the same branch structure."""
    instructions = _parallel_graph_instructions()
    instructions[11:11] = [
        struct.pack("<4I", (4 << 16) | 43, 2, 30, 4),
        struct.pack("<4I", (4 << 16) | 28, 37, 2, 30),
        struct.pack("<7I", (7 << 16) | 44, 37, 38, 5, 4, 4, 5),
        struct.pack("<7I", (7 << 16) | 44, 37, 48, 4, 4, 5, 5),
        struct.pack("<5I", (5 << 16) | 4163, 39, 2, 30, 38),
        struct.pack("<5I", (5 << 16) | 4163, 49, 2, 30, 48),
        struct.pack("<3I", (3 << 16) | 46, 39, 50),
        struct.pack("<3I", (3 << 16) | 46, 39, 51),
    ]
    for index, instruction in enumerate(instructions):
        words = list(struct.unpack(f"<{len(instruction) // 4}I", instruction))
        if words[0] & 0xFFFF != 12 or words[2] not in {100, 110, 120, 111, 121, 130}:
            continue
        if words[2] in (110, 120):
            weight_id = 50 if words[2] == 110 else 51
            words = [
                (15 << 16) | 12,
                49,
                words[2],
                10,
                2,
                0,
                0,
                0,
                0,
                0,
                100,
                weight_id,
                0,
                0,
                0,
            ]
        else:
            words[1] = 49
        instructions[index] = struct.pack(f"<{len(words)}I", *words)

    matches = _detect_parallel_graph(instructions)

    assert len(matches) == 1
    assert matches[0].branches == ((110, 111), (120, 121))


@pytest.mark.parametrize(
    "change",
    [
        {"second_branch_op": 12},
        {"second_branch_shape": 19},
        {"second_clamp_limit": 6},
        {"join_inputs": (100, 121)},  # Skip connection, not parallel paths.
    ],
)
def test_detect_similar_parallel_branches_rejects_different_paths(change) -> None:
    """Operator, shape, attribute, and topology differences do not match."""
    assert _detect_parallel_graph(_parallel_graph_instructions(**change)) == []


def test_detect_similar_parallel_branches_ignores_shared_constants() -> None:
    """The shared CLAMP constants cannot create a dataflow fork."""
    instructions = _parallel_graph_instructions()
    instructions[12] = struct.pack("<6I", (6 << 16) | 12, 9, 110, 10, 64, 900)
    instructions[13] = struct.pack("<6I", (6 << 16) | 12, 9, 120, 10, 64, 901)
    assert _detect_parallel_graph(instructions) == []


def test_detect_similar_parallel_branches_ignores_graph_constant_fork() -> None:
    """A graph constant feeding two paths is not a reported fork."""
    instructions = _parallel_graph_instructions()
    instructions[11] = struct.pack("<4I", (4 << 16) | 4181, 9, 100, 4)

    assert _detect_parallel_graph(instructions) == []


def test_detect_similar_parallel_branches_requires_known_shapes() -> None:
    """Unknown tensor dimensions do not establish branch compatibility."""
    instructions = _parallel_graph_instructions()
    instructions[9] = struct.pack("<3I", (3 << 16) | 4163, 9, 2)

    assert _detect_parallel_graph(instructions) == []


def test_detect_similar_parallel_branches_stays_within_one_segment() -> None:
    """SPIR-V result IDs from separate graph segments cannot form a region."""
    assert (
        _detect_parallel_graph(_parallel_graph_instructions(), second_segment=True)
        == []
    )
