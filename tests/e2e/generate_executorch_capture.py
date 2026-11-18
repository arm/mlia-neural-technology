# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Export and execute a model, then generate synthetic ETDump timing samples."""

import struct
import sys
from pathlib import Path


def generate(tmp_path: Path, method_name: str) -> None:
    """Execute a model and serialize deterministic samples for its record."""
    import torch
    from executorch.devtools.etdump.schema_flatcc import (
        ETDumpFlatCC,
        Event,
        ProfileEvent,
        RunData,
    )
    from executorch.devtools.etdump.serialize import serialize_to_etdump_flatcc
    from executorch.exir import to_edge_transform_and_lower
    from executorch.runtime import Runtime

    model = torch.nn.Sequential(torch.nn.ReLU()).eval()
    inputs = (torch.tensor([-2.0, 0.0, 3.0]),)
    pt2_path = tmp_path / "model.pt2"
    torch.export.save(torch.export.export(model, inputs), pt2_path)

    edge_program = to_edge_transform_and_lower(
        {method_name: torch.export.load(pt2_path)}, generate_etrecord=True
    )
    executable = edge_program.to_executorch()
    record_path = tmp_path / "model.etrecord"
    executable.get_etrecord().save(str(record_path))
    pte_path = tmp_path / "model.pte"
    pte_path.write_bytes(executable.buffer)

    runtime_program = Runtime.get().load_program(str(pte_path))
    runtime_method = runtime_program.load_method(method_name)
    for _ in range(2):
        outputs = runtime_method.execute(inputs)
        torch.testing.assert_close(outputs[0], model(*inputs))

    dump_path = tmp_path / "run.etdump"
    # Released runtime wheels need not enable on-device event tracing. Serialize
    # controlled samples for the single ReLU instruction using the real schema;
    # this exercises Inspector and source mapping without mocking either parser.
    dump_data = serialize_to_etdump_flatcc(
        ETDumpFlatCC(
            version=0,
            run_data=[
                RunData(
                    name="Execute",
                    bundled_input_index=0,
                    allocators=[],
                    events=[
                        Event(
                            profile_event=ProfileEvent(
                                name="aten::relu",
                                chain_index=0,
                                instruction_id=0,
                                delegate_debug_id_int=-1,
                                delegate_debug_id_str=None,
                                delegate_debug_metadata=None,
                                start_time=1_000_000,
                                end_time=1_000_000 + duration,
                            ),
                            allocation_event=None,
                            debug_event=None,
                        )
                    ],
                )
                for duration in (1_000_000, 2_000_000)
            ],
        )
    )
    # Inspector reads size-prefixed ETDump; the serializer emits a plain buffer.
    dump_path.write_bytes(struct.pack("<I", len(dump_data)) + dump_data)


if __name__ == "__main__":
    generate(Path(sys.argv[1]), sys.argv[2])
