# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Prepare GCPE and its VGF binding from the existing vendor inputs."""

import importlib.util
import shutil
import tarfile
from pathlib import Path


def _extract_estimator(archive: Path, destination: Path) -> None:
    """Extract the single usable GCPE executable from a verified vendor archive."""
    with tarfile.open(archive) as bundle:
        matches = [
            member
            for member in bundle.getmembers()
            if member.isfile()
            and Path(member.name).name == "graph-compiler-performance-estimator"
        ]
        if len(matches) != 1 or matches[0].size == 0:
            raise ValueError("Expected one non-empty GCPE executable")
        stream = bundle.extractfile(matches[0])
        assert stream is not None
        with stream, destination.open("wb") as output:
            shutil.copyfileobj(stream, output)


def prepare(
    root: Path, *, architecture: str | None = None, package: str = "nx"
) -> None:
    """Verify native inputs before assembling the current NX runtime."""
    spec = importlib.util.spec_from_file_location(
        "nx_vendor_build", root / "hatch_build.py"
    )
    assert spec is not None and spec.loader is not None
    vendor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vendor)
    inputs = root / "runtime/inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    if package == "vgf-reader":
        binding = vendor._build_vgfpy(root)
        shutil.copyfile(binding, inputs / binding.name)
        return
    directory = root / "src/mlia/_vendor/artifacts/nx-performance-estimator"
    digest, name = vendor._read_expected_sha256(directory / ".sha256.linux")
    archive = directory / name
    if not archive.is_file() or vendor._file_sha256(archive) != digest:
        vendor._download_and_verify(
            vendor._load_vendor_urls()["graph-compiler-performance-estimator"],
            archive,
            digest,
        )
    executable = inputs / "graph-compiler-performance-estimator"
    _extract_estimator(archive, executable)
    executable.chmod(0o755)


def package_files(root: Path, package: str, architecture: str | None) -> dict[str, str]:
    """Keep the native executable and its canonical vendor licenses together."""
    inputs = root / "runtime/inputs"
    licenses = (
        root / "src/mlia/_vendor/artifacts/nx-performance-estimator/license_terms"
    )
    if package == "vgf-reader":
        (binding,) = inputs.glob("vgfpy*.so")
        return {str(binding): binding.name}
    return {
        str(
            inputs / "graph-compiler-performance-estimator"
        ): "mlia_runtime_assets/tools/graph-compiler-performance-estimator",
        str(
            licenses / "license_agreement.txt"
        ): "mlia_runtime_assets/resources/licenses/GCPE-LICENSE.txt",
        str(
            licenses / "third_party_licenses"
        ): "mlia_runtime_assets/resources/licenses/third_party_licenses",
    }
