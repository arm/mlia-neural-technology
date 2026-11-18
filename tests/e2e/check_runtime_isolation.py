# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Exercise first-use CLI execution from installed wheels in a clean frontend."""

import argparse
import json
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path


def inventory() -> dict[str, str]:
    """Read installed distributions without importing execution libraries."""
    return {
        dist.metadata["Name"].lower().replace("_", "-"): dist.version
        for dist in distributions()
    }


def main() -> None:
    """Provision the default NX runtime through the same CLI path users take."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = inventory()
    forbidden = {
        "torch",
        "executorch",
        "ai-ml-sdk-model-converter",
        "tosa-tools",
        "vgfpy",
    }
    assert not forbidden.intersection(before), "Use a clean frontend environment"
    command = [
        str(Path(sys.executable).with_name("mlia")),
        "check",
        "-t",
        "neural-technology",
        str(args.model),
        "--performance",
        "--json",
        "--noninteractive",
        "--i-agree-to-the-contained-eula",
        "--output-dir",
        str(args.output),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout)
    assert result["results"] and all(
        item["status"] == "ok" for item in result["results"]
    )
    assert inventory() == before, "Runtime execution changed frontend dependencies"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "frontend-isolation.json").write_text(json.dumps(before, indent=2))
    print("Fresh frontend CLI execution and dependency isolation passed")


if __name__ == "__main__":
    main()
