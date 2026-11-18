# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Write TOSA models with unique operator labels for compiler attribution."""

import ctypes
import json
import logging
import os
import sys
from pathlib import Path

from mlia.backend.ml_sdk_model_converter.tosa_reader import (
    TosaOp,
    _RE_MLIR_OP_LINE,
    read_tosa_flatbuffer_ops,
    read_tosa_mlir_ops,
)
from mlia.nx_utils.boundaries.filesystem import write_persistent_state_bytes_with_notice
from mlia.nx_utils.debug_metadata import get_debug_node_name

logger = logging.getLogger(__name__)


def _assign_synthetic_labels(tosa_ops: dict[int, TosaOp]) -> None:
    """Give every parsed operation a unique label, preserving its original prefix."""
    counts: dict[str, int] = {}
    for op in tosa_ops.values():
        node_name = get_debug_node_name(op.loc)
        prefix = node_name or op.loc or "unknown"
        index = counts.get(prefix, 0)
        label = f"{prefix}_{index}"
        counts[prefix] = index + 1
        if node_name:
            metadata = json.loads(op.loc)
            if metadata.get("node_name"):
                metadata["node_name"] = label
            aten_info = metadata.get("aten_info")
            if isinstance(aten_info, dict) and aten_info.get("node_name"):
                aten_info["node_name"] = label
            op.loc = json.dumps(metadata, ensure_ascii=False)
        else:
            op.loc = label


def prepare_tosa_model(tosa_path: Path, output_dir: Path) -> Path:
    """Assign unique labels and write a matching converter input.

    Empty labels become unknown_<n>; existing labels become <label>_<n>.
    Structured debug metadata keeps its module and code stacks; only the node
    name changes. The processed model supplies labels for compiler attribution.
    """
    # TOSA serialization runs in the worker environment.
    from tosa import TosaGraph
    from tosa_serializer import TOSA_VERSION_MAJOR, TOSA_VERSION_MINOR, TosaSerializer

    if tosa_path.suffix == ".tosamlir":
        tosa_ops = read_tosa_mlir_ops(tosa_path, preserve_metadata=True)
    else:
        version = TosaGraph.TosaGraph.GetRootAs(tosa_path.read_bytes()).Version()
        major, minor = version._Major(), version._Minor()
        if major != TOSA_VERSION_MAJOR or minor > TOSA_VERSION_MINOR:
            raise ValueError(
                f"Unsupported TOSA version {major}.{minor} in {tosa_path}: "
                f"tosa-tools requires major {TOSA_VERSION_MAJOR} and "
                f"minor <= {TOSA_VERSION_MINOR}."
            )
        tosa_ops = read_tosa_flatbuffer_ops(tosa_path, preserve_metadata=True)
    # Unique labels let us recover a compiler record for each TOSA operation,
    # even when operations originally shared a label.
    _assign_synthetic_labels(tosa_ops)
    annotated_path = output_dir / f"{tosa_path.stem}_processed{tosa_path.suffix}"
    if tosa_path.suffix == ".tosamlir":
        lines = []
        for line in tosa_path.read_text(encoding="utf-8").splitlines(keepends=True):
            if match := _RE_MLIR_OP_LINE.search(line):
                label = json.dumps(tosa_ops[int(match[1])].loc, ensure_ascii=False)
                if match[4] is not None:
                    start, end = match.span(4)
                    line = line[:start] + label + line[end:]
                else:
                    newline = "\n" if line.endswith("\n") else ""
                    line = f"{line.rstrip()} loc({label}){newline}"
            lines.append(line)
        write_persistent_state_bytes_with_notice(
            logger,
            "writing processed TOSA MLIR model",
            annotated_path,
            "".join(lines).encode("utf-8"),
        )
        return annotated_path

    serializer = TosaSerializer(
        targetMajor=version._Major(),
        targetMinor=version._Minor(),
        targetPatch=version._Patch(),
        targetDraft=version._Draft(),
    )

    # Keep native serializer diagnostics out of structured stdout.
    fflush = ctypes.CDLL(None).fflush
    fflush.argtypes = [ctypes.c_void_p]
    fflush.restype = ctypes.c_int
    # flush any outstanding stdout
    sys.stdout.flush()
    fflush(None)
    stdout_fd = os.dup(1)
    try:
        os.dup2(2, 1)  # redirect stdout to stderr
        loaded = serializer.loadTosaFlatbuffer(str(tosa_path))
    finally:
        # Flush before restoring fd 1, including when loading raises.
        fflush(None)
        os.dup2(stdout_fd, 1)
        os.close(stdout_fd)
    if not loaded:
        raise RuntimeError(f"Failed to load TOSA model {tosa_path}")

    op_id = 0
    for region in serializer.regions:
        for block in region.basicBlocks:
            for operation in block.operators:
                operation.location.text = tosa_ops[op_id].loc
                op_id += 1

    write_persistent_state_bytes_with_notice(
        logger,
        "writing processed TOSA model",
        annotated_path,
        serializer.serialize(),
    )
    return annotated_path
