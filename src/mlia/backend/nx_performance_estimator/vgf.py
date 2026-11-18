# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""VGF helpers for the NX performance estimator."""

from __future__ import annotations

import logging
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlia.core.output_schema as schema
from mlia.backend.nx_performance_estimator.debug_info import (
    SpirvDebugNameMap,
    read_vgf_spirv_debug_names,
)
from mlia.backend.nx_performance_estimator.provenance import (
    source_provenance_from_api_label,
)
from mlia.nx_utils.boundaries.filesystem import (
    ensure_user_output_directory,
    mapped_file_view,
    write_user_output_binary,
)
from mlia.utils.misc import summarize_list

vgfpy: Any = None  # Imported only when native VGF decoding is requested.

logger = logging.getLogger(__name__)

COMPUTE_SEGMENTS_SKIPPED_WARNING = (
    "VGF compute segment(s) {segments} will not be estimated by the NX "
    "Performance Estimator and will not contribute to performance totals."
)


@dataclass(frozen=True)
class GCPEVGFSegment:
    """A VGF input that GCPE can process for one original VGF segment."""

    segment_index: int
    segment_name: str
    path: Path
    debug_names: SpirvDebugNameMap
    structural_source_operator_ids: list[str]
    structural_source_operator_names: dict[str, str] = field(default_factory=dict)
    spirv: bytes = b""


class GCPEVGFSegments(list[GCPEVGFSegment]):
    """Prepared GCPE VGF segment inputs and skipped segment metadata."""

    def __init__(
        self,
        segments: list[GCPEVGFSegment],
        skipped_compute_segments: list[int] | None = None,
    ) -> None:
        """Initialize graph segments and original compute-segment indexes."""
        super().__init__(segments)
        self.skipped_compute_segments = skipped_compute_segments or []


def _for_each_vgf_op(
    path: Path, callback: Callable[[int, bytes], None], reader: Any
) -> None:
    """Call ``callback(segment_index, op_bytes)`` for every SPIR-V instruction.

    Visit all segments in model-sequence order, including compute segments.
    Each instruction includes its word-count/opcode word and all operands;
    the five-word module header is excluded. Shared modules are visited once
    per segment that references them. Non-SPIR-V segments raise ``ValueError``.

    Map the file read-only and use buffer views for module data. Only the
    current instruction is copied to ``bytes``, so callbacks can retain it
    after the mapping closes. Callback exceptions propagate to the caller.
    """
    if path.stat().st_size == 0:
        raise ValueError(f"Invalid empty VGF file: {path}")
    with mapped_file_view(path) as data:
        decoded = _decode_vgf(data, reader, path)
        for segment_index in range(decoded.sequence.modelSequenceTableSize()):
            module_index = decoded.sequence.getSegmentModuleIndex(segment_index)
            if not decoded.modules.isSPIRV(
                module_index
            ) or not decoded.modules.hasSPIRVCode(module_index):
                raise ValueError(
                    f"VGF segment {segment_index} does not contain SPIR-V code"
                )
            with (
                memoryview(decoded.modules.getSPIRVModuleCode(module_index)) as words,
                words.cast("B") as code,
            ):
                if (
                    len(code) < 20
                    or len(code) % 4
                    or struct.unpack_from("<I", code)[0] != 0x07230203
                ):
                    raise ValueError(
                        f"Invalid SPIR-V module in VGF segment {segment_index}"
                    )
                offset = 20
                while offset < len(code):
                    word_count = struct.unpack_from("<I", code, offset)[0] >> 16
                    end = offset + word_count * 4
                    if word_count == 0 or end > len(code):
                        raise ValueError(
                            f"Invalid SPIR-V instruction in VGF segment "
                            f"{segment_index} at byte offset {offset}"
                        )
                    callback(segment_index, bytes(code[offset:end]))
                    offset = end


def prepare_gcpe_compatible_vgfs(path: Path, output_dir: Path) -> GCPEVGFSegments:
    """Return single-segment VGF files suitable for GCPE.

    GCPE's VGF command-line path currently asserts that the input VGF contains
    exactly one graph segment. For single-segment VGFs this returns the original
    file. For multi-segment VGFs this decodes the original VGF and writes one
    temporary single-segment wrapper VGF per graph segment.
    """
    return _prepare_gcpe_compatible_vgfs(path, output_dir, _reader())


def validate_gcpe_compatible_vgf(path: Path) -> None:
    """Validate that a VGF can be converted into GCPE-compatible inputs."""
    _validate_gcpe_compatible_vgf(path, _reader())


def _prepare_gcpe_compatible_vgfs(
    path: Path, output_dir: Path, vgfpy_module: Any
) -> GCPEVGFSegments:
    with mapped_file_view(path) as data:
        decoded = _decode_vgf(data, vgfpy_module, path)
        segment_count = decoded.sequence.modelSequenceTableSize()

        if segment_count == 1:
            segment_type = decoded.sequence.getSegmentType(0)
            if segment_type == vgfpy_module.ModuleType.Graph:
                debug_names = read_vgf_spirv_debug_names(path)
                return GCPEVGFSegments(
                    [
                        GCPEVGFSegment(
                            segment_index=0,
                            segment_name=str(decoded.sequence.getSegmentName(0)),
                            path=path,
                            debug_names=debug_names,
                            structural_source_operator_ids=(
                                _segment_structural_source_operator_ids(0, debug_names)
                            ),
                            structural_source_operator_names=(
                                _segment_structural_source_operator_names(
                                    0, debug_names
                                )
                            ),
                            spirv=_segment_spirv(decoded, 0),
                        )
                    ]
                )
            elif segment_type == vgfpy_module.ModuleType.Compute:
                _warn_compute_segments_skipped([0])
                return GCPEVGFSegments([], skipped_compute_segments=[0])
            else:
                raise _unsupported_segment_type(path, 0, segment_type)

        ensure_user_output_directory(output_dir, parents=True)
        segments = []
        skipped_compute_segments = []
        for segment_index in range(segment_count):
            segment_type = decoded.sequence.getSegmentType(segment_index)
            if segment_type == vgfpy_module.ModuleType.Graph:
                segment_path = output_dir / f"{path.stem}_segment_{segment_index}.vgf"
                _write_single_segment_vgf(
                    decoded, segment_index, segment_path, vgfpy_module
                )
                debug_names = read_vgf_spirv_debug_names(segment_path)
                segments.append(
                    GCPEVGFSegment(
                        segment_index=segment_index,
                        segment_name=str(
                            decoded.sequence.getSegmentName(segment_index)
                        ),
                        path=segment_path,
                        debug_names=debug_names,
                        structural_source_operator_ids=(
                            _segment_structural_source_operator_ids(
                                segment_index, debug_names
                            )
                        ),
                        structural_source_operator_names=(
                            _segment_structural_source_operator_names(
                                segment_index, debug_names
                            )
                        ),
                        spirv=_segment_spirv(decoded, segment_index),
                    )
                )
            elif segment_type == vgfpy_module.ModuleType.Compute:
                skipped_compute_segments.append(segment_index)
            else:
                raise _unsupported_segment_type(path, segment_index, segment_type)

        if skipped_compute_segments:
            _warn_compute_segments_skipped(skipped_compute_segments)

        return GCPEVGFSegments(segments, skipped_compute_segments)


def _segment_structural_source_operator_ids(
    segment_index: int, debug_names: SpirvDebugNameMap
) -> list[str]:
    """Return canonical VGF source-operator IDs for one original segment."""
    return [
        schema.vgf_source_operator_id(segment_index, int(spirv_id))
        for spirv_id in debug_names.spirv_ids
    ]


def _segment_structural_source_operator_names(
    segment_index: int, debug_names: SpirvDebugNameMap
) -> dict[str, str]:
    """Return available friendly names keyed by canonical source-operator ID."""
    names = {}
    for spirv_id, debug_name in debug_names.spirv_id_to_debug_name.items():
        if not debug_name:
            continue
        provenance = source_provenance_from_api_label(debug_name)
        names[schema.vgf_source_operator_id(segment_index, int(spirv_id))] = (
            provenance.name or provenance.display_label
        )
    return names


def _validate_gcpe_compatible_vgf(path: Path, vgfpy_module: Any) -> None:
    with mapped_file_view(path) as data:
        decoded = _decode_vgf(data, vgfpy_module, path)
        segment_count = decoded.sequence.modelSequenceTableSize()

        for segment_index in range(segment_count):
            segment_type = decoded.sequence.getSegmentType(segment_index)
            if segment_type == vgfpy_module.ModuleType.Graph:
                _validate_graph_resource_shapes(decoded, path, segment_index)
            elif segment_type == vgfpy_module.ModuleType.Compute:
                continue
            else:
                raise _unsupported_segment_type(path, segment_index, segment_type)


def _validate_graph_resource_shapes(
    decoded: _DecodedVGF, path: Path, segment_index: int
) -> None:
    """Check resources consumed by GCPE without rejecting skipped compute data."""
    sequence = decoded.sequence
    resources: dict[int, str] = {}
    handles = [
        ("input", sequence.getSegmentInputBindingSlotsHandle(segment_index)),
        ("output", sequence.getSegmentOutputBindingSlotsHandle(segment_index)),
    ]
    handles.extend(
        (
            f"descriptor set {index}",
            sequence.getDescriptorBindingSlotsHandle(segment_index, index),
        )
        for index in range(sequence.getSegmentDescriptorSetInfosSize(segment_index))
    )
    for label, handle in handles:
        for slot in range(sequence.getBindingsSize(handle)):
            resource = sequence.getBindingSlotMrtIndex(handle, slot)
            binding = sequence.getBindingSlotBinding(handle, slot)
            resources.setdefault(resource, f"{label} binding {binding}")
    for index in _view_to_list(sequence.getSegmentConstantIndexes(segment_index)):
        resource = decoded.constants.getConstantMrtIndex(index)
        resources.setdefault(resource, f"constant {index}")

    unshaped = []
    for resource, label in resources.items():
        shape = _view_to_list(decoded.resources.getTensorShape(resource))
        # Published models also use INT64_MIN, not just -1, for unknown dimensions.
        if any(dimension < 0 for dimension in shape):
            dimensions = ", ".join(
                "?" if dimension < 0 else str(dimension) for dimension in shape
            )
            unshaped.append(f"{label}, resource {resource}, shape [{dimensions}]")

    if unshaped:
        raise ValueError(
            f"Cannot estimate unshaped VGF '{path}': segment {segment_index} "
            f"('{sequence.getSegmentName(segment_index)}') has unresolved tensor "
            f"dimensions: {summarize_list(unshaped)}. "
            "GCPE requires concrete tensor dimensions. Choose the input dimensions "
            "for your workload and shape-specialize both the SPIR-V graph and VGF "
            "resource table before retrying, or use an already shaped VGF. "
            "MLIA does not automatically shape-specialize VGF models."
        )


def _unsupported_segment_type(
    path: Path, segment_index: int, segment_type: Any
) -> ValueError:
    return ValueError(
        "GCPE currently supports only graph and skipped compute VGF segments; "
        f"'{path}' has segment {segment_index} with type {segment_type!s}."
    )


def _warn_compute_segments_skipped(segment_indexes: list[int]) -> None:
    logger.warning(
        COMPUTE_SEGMENTS_SKIPPED_WARNING.format(
            segments=summarize_list(segment_indexes)
        )
    )


@dataclass
class _DecodedVGF:
    data: memoryview
    header: Any
    modules: Any
    sequence: Any
    resources: Any
    constants: Any


def _decode_vgf(data: memoryview, vgfpy_module: Any, path: Path) -> _DecodedVGF:
    header = _create_header_decoder(data, vgfpy_module)
    if header is None or not header.IsValid():
        raise ValueError(f"Invalid VGF file: {path}")

    modules = _create_section_decoder(
        vgfpy_module.CreateModuleTableDecoder,
        data,
        size=header.GetModuleTableSize(),
        offset=header.GetModuleTableOffset(),
    )
    sequence = _create_section_decoder(
        vgfpy_module.CreateModelSequenceTableDecoder,
        data,
        size=header.GetModelSequenceTableSize(),
        offset=header.GetModelSequenceTableOffset(),
    )
    resources = _create_section_decoder(
        vgfpy_module.CreateModelResourceTableDecoder,
        data,
        size=header.GetModelResourceTableSize(),
        offset=header.GetModelResourceTableOffset(),
    )
    constants = _create_section_decoder(
        vgfpy_module.CreateConstantDecoder,
        data,
        size=header.GetConstantsSize(),
        offset=header.GetConstantsOffset(),
    )

    if sequence is None:
        raise ValueError(f"Invalid VGF model sequence table: {path}")
    if modules is None:
        raise ValueError(f"Invalid VGF module table: {path}")
    if resources is None:
        raise ValueError(f"Invalid VGF model resource table: {path}")
    if constants is None:
        raise ValueError(f"Invalid VGF constant table: {path}")

    return _DecodedVGF(data, header, modules, sequence, resources, constants)


def _create_header_decoder(data: memoryview, vgfpy_module: Any) -> Any:
    try:
        return vgfpy_module.CreateHeaderDecoder(data)
    except TypeError:
        return vgfpy_module.CreateHeaderDecoder(
            data, vgfpy_module.HeaderSize(), len(data)
        )


def _create_section_decoder(
    factory: Any,
    data: memoryview,
    size: int,
    *,
    offset: int,
) -> Any:
    with data[offset : offset + size] as section:
        try:
            return factory(section)
        except TypeError:
            return factory(section, size)


def _segment_spirv(decoded: _DecodedVGF, segment_index: int) -> bytes:
    """Return the exact little-endian SPIR-V bytes for one decoded graph segment."""
    module_index = decoded.sequence.getSegmentModuleIndex(segment_index)
    if not decoded.modules.isSPIRV(module_index) or not decoded.modules.hasSPIRVCode(
        module_index
    ):
        raise ValueError(f"VGF segment {segment_index} does not contain SPIR-V code")
    return _spirv_words_to_bytes(decoded.modules.getSPIRVModuleCode(module_index))


def _write_single_segment_vgf(
    decoded: _DecodedVGF, segment_index: int, output_path: Path, vgfpy_module: Any
) -> None:
    if not hasattr(vgfpy_module, "CreateEncoder"):
        raise RuntimeError(
            "vgfpy does not provide the encoder API required to split VGFs"
        )

    encoder = vgfpy_module.CreateEncoder(
        decoded.header.GetEncoderVulkanHeadersVersion()
    )
    module_index = decoded.sequence.getSegmentModuleIndex(segment_index)
    if not decoded.modules.isSPIRV(module_index) or not decoded.modules.hasSPIRVCode(
        module_index
    ):
        raise ValueError(f"VGF segment {segment_index} does not contain SPIR-V code")

    module = encoder.AddModule(
        decoded.sequence.getSegmentType(segment_index),
        str(decoded.modules.getModuleName(module_index)),
        str(decoded.modules.getModuleEntryPoint(module_index)),
        _view_to_list(decoded.modules.getSPIRVModuleCode(module_index)),
    )

    resources: dict[int, Any] = {}
    binding_slots: dict[tuple[int, int], Any] = {}

    def add_resource(mrt_index: int) -> Any:
        if mrt_index in resources:
            return resources[mrt_index]

        category = decoded.resources.getCategory(mrt_index)
        vk_format = decoded.resources.getVkFormat(mrt_index)
        shape = _view_to_list(decoded.resources.getTensorShape(mrt_index))
        strides = _view_to_list(decoded.resources.getTensorStride(mrt_index))

        if category == vgfpy_module.ResourceCategory.Input:
            descriptor_type = decoded.resources.getDescriptorType(mrt_index)
            resource = encoder.AddInputResource(
                descriptor_type, vk_format, shape, strides
            )
        elif category == vgfpy_module.ResourceCategory.Output:
            descriptor_type = decoded.resources.getDescriptorType(mrt_index)
            resource = encoder.AddOutputResource(
                descriptor_type, vk_format, shape, strides
            )
        elif category == vgfpy_module.ResourceCategory.Intermediate:
            descriptor_type = decoded.resources.getDescriptorType(mrt_index)
            resource = encoder.AddIntermediateResource(
                descriptor_type, vk_format, shape, strides
            )
        elif category == vgfpy_module.ResourceCategory.Constant:
            resource = encoder.AddConstantResource(vk_format, shape, strides)
        else:
            raise ValueError(f"Unsupported VGF resource category {category!s}")

        resources[mrt_index] = resource
        return resource

    def copy_binding_slot(binding_handle: Any, slot_index: int) -> Any:
        binding = decoded.sequence.getBindingSlotBinding(binding_handle, slot_index)
        mrt_index = decoded.sequence.getBindingSlotMrtIndex(binding_handle, slot_index)
        key = (binding, mrt_index)
        if key not in binding_slots:
            binding_slots[key] = encoder.AddBindingSlot(
                binding, add_resource(mrt_index)
            )
        return binding_slots[key]

    descriptor_refs = []
    for descriptor_index in range(
        decoded.sequence.getSegmentDescriptorSetInfosSize(segment_index)
    ):
        handle = decoded.sequence.getDescriptorBindingSlotsHandle(
            segment_index, descriptor_index
        )
        descriptor_refs.append(
            encoder.AddDescriptorSetInfo(
                [
                    copy_binding_slot(handle, slot_index)
                    for slot_index in range(decoded.sequence.getBindingsSize(handle))
                ]
            )
        )

    input_handle = decoded.sequence.getSegmentInputBindingSlotsHandle(segment_index)
    input_refs = [
        copy_binding_slot(input_handle, slot_index)
        for slot_index in range(decoded.sequence.getBindingsSize(input_handle))
    ]
    output_handle = decoded.sequence.getSegmentOutputBindingSlotsHandle(segment_index)
    output_refs = [
        copy_binding_slot(output_handle, slot_index)
        for slot_index in range(decoded.sequence.getBindingsSize(output_handle))
    ]

    segment_constant_indexes = _view_to_list(
        decoded.sequence.getSegmentConstantIndexes(segment_index)
    )
    constant_refs = _copy_constants_preserving_indexes(
        decoded, segment_constant_indexes, add_resource, encoder
    )

    push_constant_handle = decoded.sequence.getSegmentPushConstRange(segment_index)
    push_constant_refs = [
        encoder.AddPushConstRange(
            decoded.sequence.getPushConstRangeStageFlags(
                push_constant_handle, range_index
            ),
            decoded.sequence.getPushConstRangeOffset(push_constant_handle, range_index),
            decoded.sequence.getPushConstRangeSize(push_constant_handle, range_index),
        )
        for range_index in range(
            decoded.sequence.getPushConstRangesSize(push_constant_handle)
        )
    ]

    dispatch_shape = _view_to_list(
        decoded.sequence.getSegmentDispatchShape(segment_index)
    )
    if len(dispatch_shape) != 3:
        dispatch_shape = [0, 0, 0]

    encoder.AddSegmentInfo(
        module,
        str(decoded.sequence.getSegmentName(segment_index)),
        descriptor_refs,
        input_refs,
        output_refs,
        [constant_refs[index] for index in segment_constant_indexes],
        dispatch_shape,
        push_constant_refs,
    )
    encoder.AddModelSequenceInputsOutputs()
    encoder.Finish()

    if not write_user_output_binary(output_path, encoder.WriteTo):
        raise RuntimeError(f"Failed to write single-segment VGF: {output_path}")


def _copy_constants_preserving_indexes(
    decoded: _DecodedVGF,
    segment_constant_indexes: list[int],
    add_resource: Any,
    encoder: Any,
) -> dict[int, Any]:
    if not segment_constant_indexes:
        return {}

    constant_refs = {}
    for constant_index in range(max(segment_constant_indexes) + 1):
        mrt_index = decoded.constants.getConstantMrtIndex(constant_index)
        resource = add_resource(mrt_index)
        sparsity_dimension = (
            decoded.constants.getConstantSparsityDimension(constant_index)
            if decoded.constants.isSparseConstant(constant_index)
            else -1
        )
        constant_ref = encoder.AddConstant(
            resource,
            _view_to_bytes(decoded.constants.getConstant(constant_index)),
            sparsity_dimension,
        )
        if _ref_value(constant_ref) != constant_index:
            raise ValueError(
                "Unable to preserve VGF graph constant indexes while splitting "
                f"segment; expected {constant_index}, got {_ref_value(constant_ref)}."
            )
        constant_refs[constant_index] = constant_ref

    return constant_refs


def _ref_value(ref: Any) -> int:
    return int(getattr(ref, "reference", ref))


def _view_to_list(view: Any) -> list:
    if view is None:
        return []
    return list(view)


def _spirv_words_to_bytes(view: Any) -> bytes:
    """Pack a VGF decoder's uint32 SPIR-V view as raw little-endian bytes."""
    words = _view_to_list(view)
    return struct.pack(f"<{len(words)}I", *words)


def _view_to_bytes(view: Any) -> bytes:
    if view is None:
        return b""
    return bytes(view)


def _reader() -> Any:
    """Load the legacy reader only when no managed runtime is selected."""
    global vgfpy
    if vgfpy is None:
        import importlib

        try:
            vgfpy = importlib.import_module("mlia._vendor.neural_technology.vgfpy")
        except ModuleNotFoundError:
            vgfpy = importlib.import_module("vgfpy")
    return vgfpy


def for_each_vgf_op(path: Path, callback: Callable[[int, bytes], None]) -> None:
    """Read native instructions when executing the legacy local toolchain."""
    _for_each_vgf_op(path, callback, _reader())


def for_each_collected_instruction(
    path: Path, callback: Callable[[int, bytes], None]
) -> None:
    """Read extracted instructions without importing the native VGF reader."""
    with path.open("rb") as stream:
        while header := stream.read(4):
            if len(header) != 4:
                raise ValueError("Truncated SPIR-V instruction")
            words = struct.unpack("<I", header)[0] >> 16
            if words < 1:
                raise ValueError("Invalid SPIR-V instruction length")
            operands = stream.read((words - 1) * 4)
            if len(operands) != (words - 1) * 4:
                raise ValueError("Truncated SPIR-V operands")
            callback(0, header + operands)
