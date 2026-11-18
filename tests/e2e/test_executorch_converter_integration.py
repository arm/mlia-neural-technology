# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Check real model export and profiling analysis using synthetic timing samples."""

import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path

import pytest
from mlia.core.output_validation import validate_standardized_output


from mlia.backend.neural_technology_profiling_data.vgf_etdump import (
    analyze_etrecord_profiling_data,
)


@pytest.mark.slow
@pytest.mark.parametrize("method_name", ["forward", "decode"])
def test_pytorch_export_and_etdump_analysis_share_runtime(
    tmp_path: Path, method_name: str
) -> None:
    """Map synthetic profiling samples to a real model without frontend SDK imports."""
    try:
        version("mlia-converters-pytorch")
    except PackageNotFoundError:
        if os.environ.get("MLIA_REQUIRE_PYTORCH_E2E") == "1":
            pytest.fail("Combined integration requires mlia-converters-pytorch")
        pytest.skip("Install the executorch extra and test dependency group")

    # Fixture generation has heavy dependencies too: keep it in the runtime.
    from mlia.runtime.catalog import load_profile
    from mlia.runtime.manager import RuntimeManager

    profile = load_profile("arm/pytorch/artifacts")
    definition = next(
        definition
        for operation, definition in profile.stages.values()
        if operation == "pytorch/read-artifacts"
    )
    installed = RuntimeManager().install(definition)
    before = {d.metadata["Name"]: d.version for d in distributions()}
    subprocess.run(
        [
            str(installed / "venv/bin/python"),
            "-I",
            str(Path(__file__).parent / "generate_executorch_capture.py"),
            str(tmp_path),
            method_name,
        ],
        check=True,
    )
    dump_path = tmp_path / "run.etdump"
    record_path = tmp_path / "model.etrecord"
    output = analyze_etrecord_profiling_data(
        dump_path,
        record_path,
        target_profile="src/mlia/resources/target_profiles/neural-technology.toml",
    )
    validate_standardized_output(output)
    assert output["backends"][0]["configuration"]["profiling_kind"] == (
        "standard-etdump"
    )
    result = output["results"][0]
    source_ids = {
        entity["id"]
        for entity in result["entities"]
        if entity["kind"] == "source_operator"
    }
    assert source_ids
    assert all(
        identity.startswith(f"source_operator/etrecord/{method_name}/")
        for identity in source_ids
    )
    assert any(
        breakdown["entity_id"] in source_ids
        and any(
            metric.get("unit") == "ms" and metric["value"] == pytest.approx(1.5)
            for metric in breakdown["metrics"]
        )
        for breakdown in result["breakdowns"]
    )
    assert before == {d.metadata["Name"]: d.version for d in distributions()}
    assert not {"torch", "executorch"} & sys.modules.keys()
