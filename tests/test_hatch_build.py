# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Neural Technology package build metadata."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import tarfile
from collections.abc import Generator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from mlia.core.errors import ConfigurationError
from packaging import tags

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).parents[1]
PLATFORM_SHA256_FILES = {
    "Linux": ".sha256.linux",
    "Windows": ".sha256.windows",
}


@pytest.fixture()
def hatch_build(monkeypatch: pytest.MonkeyPatch) -> Generator[ModuleType, None, None]:
    """Import hatch_build with local Hatchling shims restored after the test."""
    old_hatch_build = sys.modules.get("hatch_build")
    had_hatch_build = "hatch_build" in sys.modules

    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    for module_name in (
        "hatchling",
        "hatchling.builders",
        "hatchling.builders.hooks",
        "hatchling.builders.hooks.plugin",
        "hatchling.metadata",
        "hatchling.metadata.plugin",
    ):
        monkeypatch.setitem(sys.modules, module_name, ModuleType(module_name))

    interface_module = ModuleType("hatchling.builders.hooks.plugin.interface")
    interface_module.__dict__["BuildHookInterface"] = object
    monkeypatch.setitem(
        sys.modules,
        "hatchling.builders.hooks.plugin.interface",
        interface_module,
    )

    metadata_interface_module = ModuleType("hatchling.metadata.plugin.interface")
    metadata_interface_module.__dict__["MetadataHookInterface"] = object
    monkeypatch.setitem(
        sys.modules,
        "hatchling.metadata.plugin.interface",
        metadata_interface_module,
    )

    sys.modules.pop("hatch_build", None)
    module = importlib.import_module("hatch_build")

    yield module

    if had_hatch_build:
        sys.modules["hatch_build"] = cast(ModuleType, old_hatch_build)
    else:
        sys.modules.pop("hatch_build", None)


def test_metadata_hook_update_uses_commit_hash(
    hatch_build: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """README metadata links should target the current commit."""
    (tmp_path / "README.md").write_text(
        "[Docs](docs.md)\n![Image](image.png)\n[Section](#section)",
        encoding="utf-8",
    )
    (tmp_path / "docs.md").touch()
    (tmp_path / "image.png").touch()
    monkeypatch.setattr(
        hatch_build.subprocess,
        "run",
        Mock(
            side_effect=[
                Mock(stdout=f"{tmp_path}\n"),
                Mock(stdout="0123456789abcdef\n"),
            ]
        ),
    )
    hook = hatch_build.MetadataHook()
    hook.root = str(tmp_path)
    metadata = {"version": "0.1.0"}

    hook.update(metadata)

    assert metadata["readme"] == {
        "content-type": "text/markdown",
        "text": "[Docs](https://github.com/arm/mlia-neural-technology/"
        "blob/0123456789abcdef/docs.md)\n"
        "![Image](https://raw.githubusercontent.com/arm/"
        "mlia-neural-technology/0123456789abcdef/image.png)\n"
        "[Section](https://github.com/arm/mlia-neural-technology/"
        "blob/0123456789abcdef/README.md#section)",
    }


def test_metadata_hook_update_ignores_enclosing_worktree(
    hatch_build: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """README metadata should not use a revision from a parent worktree."""
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / "README.md").write_text("[Docs](docs.md)", encoding="utf-8")
    (project_root / "docs.md").touch()
    monkeypatch.setattr(
        hatch_build.subprocess,
        "run",
        Mock(return_value=Mock(stdout=f"{tmp_path}\n")),
    )
    hook = hatch_build.MetadataHook()
    hook.root = str(project_root)
    metadata = {"version": "0.12.2"}

    hook.update(metadata)

    assert metadata["readme"] == {
        "content-type": "text/markdown",
        "text": "[Docs](https://github.com/arm/mlia-neural-technology/"
        "blob/v0.12.2/docs.md)",
    }


@pytest.mark.parametrize(
    ("version", "revision"),
    [
        ("0.12.2", "v0.12.2"),
        ("0.1.1.dev25+20a0c98", "20a0c98"),
    ],
)
def test_metadata_hook_update_falls_back_to_version_or_hash(
    hatch_build: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    version: str,
    revision: str,
) -> None:
    """README links should use the version or its hash without Git metadata."""
    (tmp_path / "README.md").write_text("[Docs](docs.md)", encoding="utf-8")
    (tmp_path / "docs.md").touch()
    monkeypatch.setattr(
        hatch_build.subprocess,
        "run",
        Mock(side_effect=hatch_build.subprocess.CalledProcessError(1, "git")),
    )
    hook = hatch_build.MetadataHook()
    hook.root = str(tmp_path)
    metadata = {"version": version}

    hook.update(metadata)

    assert metadata["readme"] == {
        "content-type": "text/markdown",
        "text": f"[Docs](https://github.com/arm/mlia-neural-technology/"
        f"blob/{revision}/docs.md)",
    }


def test_pyproject_registers_readme_metadata_hook() -> None:
    """Building the package should rewrite links in packaged README metadata."""
    pyproject = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )

    assert pyproject["tool"]["hatch"]["metadata"]["hooks"]["custom"] == {
        "path": "hatch_build.py"
    }
    assert "readme" in pyproject["project"]["dynamic"]
    assert "readme" not in pyproject["project"]


def test_frontend_wheel_bundles_runtimes_without_toolchain_dependencies() -> None:
    """Frontend builds bundle inert runtime archives without installing toolchains."""
    pyproject = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    build = pyproject["tool"]["hatch"]["build"]
    assert "src/mlia/_vendor/**" in build["targets"]["wheel"]["exclude"]
    assert build["hooks"]["custom"]["path"] == "hatch_build.py"
    assert all(
        dependency.startswith(("mlia>=", "mlia=="))
        for dependency in pyproject["project"]["dependencies"]
    )


@pytest.mark.parametrize(
    ("host_platform", "wheel_platform"),
    [
        ("manylinux_2_38_x86_64", "manylinux_2_39_x86_64"),
        ("manylinux_2_39_x86_64", "manylinux_2_39_x86_64"),
        ("manylinux_2_40_x86_64", "manylinux_2_40_x86_64"),
    ],
)
def test_linux_wheel_enforces_glibc_baseline(
    hatch_build: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    host_platform: str,
    wheel_platform: str,
) -> None:
    """Linux wheels require Ubuntu 24.04's glibc or the newer build baseline."""
    monkeypatch.setattr(
        tags,
        "sys_tags",
        lambda: iter(
            [
                tags.Tag("cp312", "cp312", "linux_x86_64"),
                tags.Tag("cp312", "cp312", host_platform),
            ]
        ),
    )
    assert hatch_build._linux_wheel_tag() == f"cp312-cp312-{wheel_platform}"


def test_linux_wheel_rejects_non_glibc_builds(
    hatch_build: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A musl build cannot be advertised as compatible with glibc."""
    monkeypatch.setattr(
        tags,
        "sys_tags",
        lambda: iter([tags.Tag("cp312", "cp312", "musllinux_1_2_x86_64")]),
    )
    with pytest.raises(RuntimeError, match="glibc"):
        hatch_build._linux_wheel_tag()


def test_build_vgfpy_configures_and_builds_pinned_source(
    hatch_build: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Build the native reader and describe its configured dependencies in the SBOM."""
    output_dir = tmp_path / hatch_build.VGF_BUILD_DIR / "_deps/vgf_library-build/src"
    output_dir.mkdir(parents=True)
    vgfpy = output_dir / (
        f"vgfpy{hatch_build.importlib.machinery.EXTENSION_SUFFIXES[0]}"
    )
    vgfpy.write_bytes(b"native extension")
    calls: list[list[str]] = []

    def record_run(command: list[str], *, check: bool) -> None:
        assert check is True
        calls.append(command)

    monkeypatch.setattr(hatch_build.subprocess, "run", record_run)

    assert hatch_build._build_vgfpy(tmp_path) == vgfpy
    build_root = tmp_path / hatch_build.VGF_BUILD_DIR
    assert calls == [
        [
            "cmake",
            "-S",
            str(tmp_path),
            "-B",
            str(build_root),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython3_EXECUTABLE={hatch_build.sys.executable}",
            f"-DPython3_INCLUDE_DIR={hatch_build.sysconfig.get_path('include')}",
        ],
        [
            "cmake",
            "--build",
            str(build_root),
            "--target",
            "vgfpy",
            "--config",
            "Release",
        ],
    ]
    (tmp_path / "CMakeLists.txt").write_text(
        'set(VGF_LIBRARY_TAG "v0.10.0" CACHE STRING "")\n'
        'set(FLATBUFFERS_TAG "v25.2.10" CACHE STRING "")\n'
    )
    (build_root / "CMakeCache.txt").write_text(
        "VGF_LIBRARY_TAG:STRING=v0.9.0\nFLATBUFFERS_TAG:STRING=v24.3.25\n"
    )
    checksum = (
        tmp_path / "src/mlia/_vendor/artifacts/nx-performance-estimator/.sha256.linux"
    )
    checksum.parent.mkdir(parents=True)
    checksum.write_text("0 graph_compiler_performance_estimator_test.tar.gz\n")
    runtime_project = tmp_path / "runtime/nx/pyproject.toml"
    runtime_project.parent.mkdir(parents=True)
    runtime_project.write_text(
        "[[tool.mlia.runtime.components]]\n"
        'name = "Neural Technology Performance Estimator"\n'
        'version = "2026-lts-r56.2"\n'
    )
    wheel = tmp_path / "example-1.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(
            "example-1.0.dist-info/METADATA",
            "Name: example\nVersion: 1.0\nLicense-Expression: MIT OR Apache-2.0\n",
        )
    monkeypatch.setattr(hatch_build, "distribution_version", lambda _: "3.1.0")
    hook = SimpleNamespace(
        root=str(tmp_path),
        target_name="wheel",
        metadata=SimpleNamespace(
            version="1.0",
            core=SimpleNamespace(
                raw_name="test-provider",
                name="test-provider",
                description="",
                license_expression="Apache-2.0",
                urls={},
            ),
        ),
    )
    build_data: dict[str, Any] = {"force_include": {str(wheel): wheel.name}}
    hatch_build._stage_package_sbom(hook, build_data)
    try:
        sbom = json.loads(Path(build_data["sbom_files"][0]).read_text())
        versions = {item["name"]: item["version"] for item in sbom["components"]}
        assert versions["ai-ml-sdk-vgf-library"] == "0.9.0"
        assert versions["FlatBuffers"] == "24.3.25"
        assert versions["graph-compiler-performance-estimator"] == "2026-lts-r56.2"
        licenses = {item["name"]: item["licenses"] for item in sbom["components"]}
        assert licenses["example"] == [{"expression": "MIT OR Apache-2.0"}]
        assert licenses["FlatBuffers"] == [{"license": {"id": "Apache-2.0"}}]
        assert licenses["graph-compiler-performance-estimator"] == [
            {"license": {"name": "Arm GCPE EULA"}}
        ]
    finally:
        hook._sbom_directory.cleanup()


@pytest.mark.parametrize("target", ["wheel", "sdist"])
def test_runtime_hook_includes_multiple_versions(tmp_path: Path, target: str) -> None:
    """Deliver every supplied runtime version and reject missing or changed archives."""
    spec = importlib.util.spec_from_file_location(
        "runtime_build_hook", PROJECT_ROOT / "runtime/hatch_runtime.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hook = module.RuntimeBuildHook(
        str(tmp_path),
        {},
        Mock(),
        SimpleNamespace(name="mlia-neural-technology", version="0.1.0"),
        str(tmp_path / "dist"),
        target,
    )
    for release in ("1", "2"):
        bundle = tmp_path / "src/mlia/resources/runtimes" / release
        bundle.mkdir(parents=True)
        (bundle / "worker-1-py3-none-any.whl").write_bytes(release.encode())
        (bundle / "definition.runtime.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "id": f"test/runtime@{release}",
                    "python": "3.12",
                    "platform": "linux",
                    "package": "worker==1",
                    "operations": {
                        "run": {"entrypoint": "worker:run", "result_schema": "test/1"}
                    },
                    "wheels": [
                        {
                            "source": "worker-1-py3-none-any.whl",
                            "sha256": hashlib.sha256(release.encode()).hexdigest(),
                        }
                    ],
                }
            )
        )
    build_data: dict[str, Any] = {}
    hook.initialize("0.0.0", build_data)
    prefix = "" if target == "wheel" else "src/"
    assert set(build_data["force_include"].values()) == {
        f"{prefix}mlia/resources/runtimes/{release}/{filename}"
        for release in ("1", "2")
        for filename in (
            "worker-1-py3-none-any.whl",
            "definition.runtime.json",
        )
    }
    archive = bundle / "worker-1-py3-none-any.whl"
    archive.write_bytes(b"changed")
    with pytest.raises(ConfigurationError, match="hash mismatch"):
        hook.initialize("0.0.0", {})
    archive.unlink()
    with pytest.raises(ConfigurationError, match="Missing wheel"):
        hook.initialize("0.0.0", {})


@pytest.mark.parametrize("compatible", [True, False])
def test_sdist_preserves_native_reader_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compatible: bool
) -> None:
    """A prepared reader retains its original ABI/platform or rejects the host."""
    spec = importlib.util.spec_from_file_location(
        "runtime_build_hook", PROJECT_ROOT / "runtime/hatch_runtime.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "runtime_resource_files", lambda *args: {})
    original = tags.Tag("cp312", "cp312", "manylinux_2_39_x86_64")
    host = original if compatible else tags.Tag("cp312", "cp312", "linux_aarch64")
    monkeypatch.setattr(tags, "sys_tags", lambda: iter([host]))
    (tmp_path / "PKG-INFO").touch()
    (tmp_path / "CMakeLists.txt").touch()
    (tmp_path / "hatch_build.py").write_text(
        "def _linux_wheel_tag():\n    raise AssertionError('Do not retag a prepared reader')\n"
    )
    prepared = tmp_path / "src/mlia/_vendor/neural_technology"
    prepared.mkdir(parents=True)
    (prepared / "vgfpy.so").touch()
    (prepared / "vgfpy-wheel-tag.txt").write_text(str(original))
    hook = module.RuntimeBuildHook(
        str(tmp_path),
        {},
        Mock(),
        SimpleNamespace(name="mlia-neural-technology", version="0.1.0"),
        str(tmp_path / "dist"),
        "wheel",
    )
    build_data: dict[str, Any] = {}
    if compatible:
        hook.initialize("0.0.0", build_data)
        assert build_data["tag"] == str(original)
        assert not build_data["pure_python"]
    else:
        with pytest.raises(ValueError, match="incompatible with this build host"):
            hook.initialize("0.0.0", build_data)


@pytest.mark.parametrize("content", [b"", b"estimator"])
def test_runtime_gcpe_extraction(tmp_path: Path, content: bytes) -> None:
    """Runtime preparation rejects empty tools before they enter the bundle."""
    spec = importlib.util.spec_from_file_location(
        "runtime_prepare", PROJECT_ROOT / "runtime/prepare.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    executable = tmp_path / "graph-compiler-performance-estimator"
    executable.write_bytes(content)
    archive = tmp_path / "gcpe.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(executable, arcname=executable.name)
    destination = tmp_path / "prepared-gcpe"
    if not content:
        with pytest.raises(ValueError, match="non-empty GCPE"):
            module._extract_estimator(archive, destination)
        assert not destination.exists()
    else:
        module._extract_estimator(archive, destination)
        assert destination.read_bytes() == content
