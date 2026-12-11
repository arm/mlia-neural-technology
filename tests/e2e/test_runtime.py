# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Exercise installed runtime packages with real models in a clean frontend."""

import json
import subprocess
import sys
from importlib.metadata import distribution, distributions
from pathlib import Path


def inventory() -> dict[str, str]:
    """Read installed distributions without importing execution libraries."""
    return {
        dist.metadata["Name"].lower().replace("_", "-"): dist.version
        for dist in distributions()
    }


def test_runtime(model: Path, tmp_path: Path) -> None:
    """Run the installed worker and verify frontend dependency isolation."""
    before = inventory()
    forbidden = {
        "torch",
        "executorch",
        "ai-ml-sdk-model-converter",
        "tosa-tools",
        "vgfpy",
    }
    assert not forbidden.intersection(before), "Use a clean frontend environment"
    frontend_files = distribution("mlia-neural-technology").files or []
    assert not any(path.name.startswith("vgfpy") for path in frontend_files)
    command = [
        str(Path(sys.executable).with_name("mlia")),
        "check",
        "-t",
        "neural-technology",
        str(model),
        "--performance",
        "--json",
        "--noninteractive",
        "--i-agree-to-the-contained-eula",
        "--output-dir",
        str(tmp_path),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout)
    assert result["results"] and all(
        item["status"] == "ok" for item in result["results"]
    )
    assert inventory() == before, "Runtime execution changed frontend dependencies"
    (tmp_path / "frontend-isolation.json").write_text(json.dumps(before, indent=2))
