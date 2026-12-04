# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Prepare package metadata and native vendor inputs for the runtime build hook."""

from __future__ import annotations

import hashlib
import importlib.machinery
import io
import json
import os
import re
import runpy
import subprocess
import sys
import sysconfig
import tomllib
import urllib.request
from email import message_from_bytes
from importlib.metadata import distribution
from importlib.metadata import version as distribution_version
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
from typing import Any, cast
from zipfile import ZipFile

from cyclonedx.contrib.license.factories import LicenseFactory
from cyclonedx.model import ExternalReference, ExternalReferenceType, XsUri
from cyclonedx.model.bom import Bom, BomMetaData
from cyclonedx.model.component import Component, ComponentType
from cyclonedx.model.license import LicenseExpression
from cyclonedx.output import make_outputter
from cyclonedx.schema import OutputFormat, SchemaVersion
from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from hatchling.metadata.plugin.interface import MetadataHookInterface
from packageurl import PackageURL
from packaging import tags

ENV_URLS = "VENDORED_ARTIFACTS_URLS"
ENV_USER = "UV_INDEX_INTERNAL_USERNAME"
ENV_TOKEN = "UV_INDEX_INTERNAL_PASSWORD"


def _replace_markdown_relative_paths(path: Path, file_name: str, revision: str) -> str:
    """Replace relative Markdown paths with links to the GitHub revision."""
    md_url = Template("https://github.com/arm/mlia-neural-technology/blob/$rev/$link")
    img_url = Template(
        "https://raw.githubusercontent.com/arm/mlia-neural-technology/$rev/$link"
    )
    md_link_pattern = r"(!?\[.+?\]\((.+?)\))"

    content = path.joinpath(file_name).read_text(encoding="utf-8")
    for match, link in re.findall(md_link_pattern, content):
        if link.startswith("#") or path.joinpath(link).exists():
            if link.startswith("#"):
                new_url = md_url.substitute(rev=revision, link=file_name + link)
            else:
                template = img_url if match[0] == "!" else md_url
                new_url = template.substitute(rev=revision, link=link)
            target = f"({link})"
            content = content.replace(
                match,
                match.replace(target, f"({new_url})", 1),
            )
    return content


def _get_revision(root: Path, fallback: str) -> str:
    """Return the current commit hash, or fallback when Git is unavailable."""
    try:
        worktree = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )

        # The source package placed inside a git repo,
        # but not a git repo itself
        if Path(worktree.stdout.strip()).resolve() != root.resolve():
            return fallback

        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return fallback

    return revision.stdout.strip() or fallback


def _get_revision_fallback(version: str) -> str:
    """Extract the commit hash from a development version when available."""
    match = re.fullmatch(r"\d+\.\d+\.\d+\.dev\d+\+([A-Za-z0-9]+)", version)
    return match.group(1) if match else f"v{version}"


class MetadataHook(MetadataHookInterface):
    """Rewrite relative links in the packaged README metadata."""

    def update(self, metadata: dict) -> None:
        """Replace the README path with its rewritten Markdown content."""
        root = Path(self.root)
        version = str(metadata.get("version", ""))
        revision_tag = _get_revision(root, _get_revision_fallback(version))
        readme = _replace_markdown_relative_paths(root, "README.md", revision_tag)
        metadata["readme"] = {
            "content-type": "text/markdown",
            "text": readme,
        }


VGF_BUILD_DIR = Path(".native/build")
MINIMUM_GLIBC = (2, 39)  # Ubuntu 24.04


def _linux_wheel_tag() -> str:
    """Preserve the native Python ABI and enforce the minimum Linux baseline."""
    for tag in tags.sys_tags():
        match = re.fullmatch(r"manylinux_(\d+)_(\d+)_(.+)", tag.platform)
        if match:
            # A newer build host may introduce newer glibc requirements.
            # Never advertise a baseline older than that host supports.
            major, minor = max(MINIMUM_GLIBC, (int(match[1]), int(match[2])))
            return str(
                tags.Tag(
                    tag.interpreter,
                    tag.abi,
                    f"manylinux_{major}_{minor}_{match[3]}",
                )
            )
    raise RuntimeError("Linux wheels must be built on a glibc-based system.")


def _find_built_vgfpy(build_root: Path) -> Path:
    """Find the vgfpy extension produced by the upstream CMake build."""
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    matches = sorted(
        path
        for path in build_root.rglob("vgfpy*")
        if path.is_file()
        and path.name.startswith("vgfpy")
        and path.name.endswith(suffixes)
    )
    if not matches:
        raise FileNotFoundError(
            f"Could not find a built vgfpy extension under {build_root}."
        )

    for path in matches:
        if "vgf_library-build" in path.parts:
            return path
    return matches[0]


def _build_vgfpy(root: Path) -> Path:
    """Build the private VGF binding pinned to GCPE's supported file format."""
    build_root = root / VGF_BUILD_DIR
    subprocess.run(
        [
            "cmake",
            "-S",
            str(root),
            "-B",
            str(build_root),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DPython3_INCLUDE_DIR={sysconfig.get_path('include')}",
        ],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_root),
            "--target",
            "vgfpy",
            "--config",
            "Release",
        ],
        check=True,
    )
    return _find_built_vgfpy(build_root)


def _read_expected_sha256(path: Path) -> tuple[str, str]:
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise RuntimeError(f"Empty sha256 file: {path}")
    parts = content.split()
    if len(parts) < 2:
        raise RuntimeError(f"Invalid sha256 file format: {path}")
    return parts[0], parts[1]


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    username = os.environ.get(ENV_USER)
    token = os.environ.get(ENV_TOKEN)
    if not username or not token:
        raise RuntimeError(
            f"Missing Artifactory credentials. Set {ENV_USER} and {ENV_TOKEN}."
        )

    req = urllib.request.Request(url)
    req.add_header("Username", username)
    req.add_header("X-JFrog-Art-Api", token)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=30) as resp, dest.open("wb") as out:
        for chunk in iter(lambda: resp.read(1024 * 1024), b""):
            out.write(chunk)


def _download_and_verify(url: str, dest: Path, expected_sha: str) -> None:
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    _download_file(url, tmp_path)
    actual_sha = _file_sha256(tmp_path)
    if actual_sha != expected_sha:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Downloaded vendor artifact hash mismatch. "
            f"Expected {expected_sha}, got {actual_sha}."
        )
    tmp_path.replace(dest)


def _load_vendor_urls() -> dict[str, str]:
    raw = os.environ.get(ENV_URLS, "")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{ENV_URLS} must be valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"{ENV_URLS} must be a JSON object mapping keys to URLs.")
    return data


def _external_reference_type(label: str) -> ExternalReferenceType:
    """Map common project URL labels to CycloneDX reference types."""
    normalized_label = re.sub(r"[^a-z]", "", label.casefold())
    return {
        "documentation": ExternalReferenceType.DOCUMENTATION,
        "homepage": ExternalReferenceType.WEBSITE,
        "issues": ExternalReferenceType.ISSUE_TRACKER,
        "issuetracker": ExternalReferenceType.ISSUE_TRACKER,
        "repository": ExternalReferenceType.SCM,
        "source": ExternalReferenceType.SCM,
    }.get(normalized_label, ExternalReferenceType.OTHER)


def create_sbom(
    *,
    name: str,
    normalized_name: str,
    version: str,
    description: str,
    license_expression: str,
    urls: dict[str, str],
) -> dict[str, Any]:
    """Create a CycloneDX SBOM describing the software contained in the wheel."""
    purl = PackageURL(type="pypi", name=normalized_name, version=version)
    component = Component(
        type=ComponentType.LIBRARY,
        name=name,
        version=version,
        bom_ref=str(purl),
        purl=purl,
        description=description or None,
        licenses=(
            [LicenseFactory().make_from_string(license_expression)]
            if license_expression
            else None
        ),
        external_references=[
            ExternalReference(
                type=_external_reference_type(label),
                url=XsUri(url),
                comment=label,
            )
            for label, url in urls.items()
        ],
    )
    bom = Bom(
        metadata=BomMetaData(
            component=component,
        )
    )

    # The wheel version and contents determine this SBOM, so omit generated
    # identifiers and timestamps to keep identical local builds reproducible.
    cast(Any, bom).serial_number = None
    cast(Any, bom.metadata).timestamp = None

    outputter = make_outputter(
        bom=bom,
        output_format=OutputFormat.JSON,
        schema_version=SchemaVersion.V1_6,
    )
    return cast(dict[str, Any], json.loads(outputter.output_as_string()))


def _sbom_component(
    name: str, version: str | None, license_name: str = "", ecosystem: str = "generic"
) -> dict:
    """Describe a bundled package using its declared identity and license."""
    component: dict[str, Any] = {"type": "library", "name": name}
    if version:
        component["version"] = version
        namespace, package = (
            name.split("/", 1)
            if ecosystem == "npm" and name.startswith("@")
            else (None, name)
        )
        component["purl"] = str(
            PackageURL(
                type=ecosystem, namespace=namespace, name=package, version=version
            )
        )
    if license_name:
        license_value = LicenseFactory().make_from_string(license_name)
        if isinstance(license_value, LicenseExpression):
            expression = re.sub(
                r"\b(and|or|with)\b",
                lambda match: match[0].upper(),
                license_value.value,
                flags=re.IGNORECASE,
            )
            component["licenses"] = [{"expression": expression}]
        else:
            component["licenses"] = [
                {
                    "license": (
                        {"id": license_value.id}
                        if license_value.id
                        else {"name": license_value.name}
                    )
                }
            ]
    return component


def _sbom_wheel(wheel: ZipFile, location: str, components: list[dict]) -> None:
    """Read bundled wheel metadata, embedded SBOMs, and copied core sources."""
    members = wheel.namelist()
    metadata = message_from_bytes(
        wheel.read(next(p for p in members if p.endswith(".dist-info/METADATA")))
    )
    name, version = metadata["Name"], metadata["Version"]
    if not name or not version:
        raise ValueError(f"Missing package identity in {location}")
    package = _sbom_component(
        name,
        version,
        metadata.get("License-Expression") or metadata.get("License") or "",
        "pypi",
    )
    package["properties"] = [{"name": "mlia:wheel-path", "value": location}]
    components.append(package)
    core = distribution("mlia")
    for item in core.files or []:
        if (
            str(item).endswith(".py")
            and str(item) in members
            and wheel.read(str(item)) == Path(str(core.locate_file(item))).read_bytes()
        ):
            components.append(
                _sbom_component(
                    "mlia",
                    core.version,
                    core.metadata["License-Expression"] or "Apache-2.0",
                    "pypi",
                )
            )
            break
    for member in sorted(members):
        if member.endswith(".whl"):
            with ZipFile(io.BytesIO(wheel.read(member))) as nested:
                _sbom_wheel(nested, location + "!/" + member, components)
        elif "/sboms/" in member and member.endswith(".cdx.json"):
            document = json.loads(wheel.read(member))
            for child in document.get("components", []):
                if (
                    child["name"].replace("_", "-").lower()
                    != name.replace("_", "-").lower()
                ):
                    components.append(child)
        elif member.endswith(("third_party_licenses.txt", "/NOTICE.txt")):
            _sbom_notices(
                wheel.read(member).decode("utf-8"), location + "!/" + member, components
            )


def _sbom_notices(text: str, source: str, components: list[dict]) -> None:
    """Read component declarations shipped in Arm vendor notices."""
    if "SECTION 1: THIRD PARTY SOFTWARE PROJECTS" in text:
        section = text.split("SECTION 1: THIRD PARTY SOFTWARE PROJECTS", 1)[1].split(
            "SECTION 2", 1
        )[0]
        for entry in re.split(r"^Name:\s*", section, flags=re.MULTILINE)[1:]:
            title = entry.splitlines()[0].strip()
            if any(
                marker in title
                for marker in (
                    "Video Processor Fast Models only",
                    "Windows OS only",
                    ".dll",
                )
            ):
                continue
            match = re.match(
                r"(.+?)[, ]+v?(\d+\.\d+[0-9A-Za-z.+_-]*|[0-9a-f]{40})\b", title
            )
            name, version = (match[1].strip(", "), match[2]) if match else (title, None)
            license_match = re.search(
                r"License\(s\):\s*(.*?)(?=^Copyright\(s\):|^Source\(s\):|\Z)",
                entry,
                re.MULTILINE | re.DOTALL,
            )
            license_name = (
                " ".join(license_match[1].split()).split("See later")[0].strip()
                if license_match
                else ""
            )
            component = _sbom_component(name, version, license_name)
            component["properties"] = [
                {"name": "mlia:inventory-source", "value": source}
            ]
            components.append(component)
    elif "Third-party components and their licenses:" in text:
        for entry in re.split(r"^Component:\s*", text, flags=re.MULTILINE)[1:]:
            title = entry.splitlines()[0].strip()
            match = re.match(r"(.+?), v(\S+)", title)
            name, version = (match[1], match[2]) if match else (title, None)
            license_match = re.search(r"^License:\s*(.+)$", entry, re.MULTILINE)
            component = _sbom_component(
                name, version, license_match[1] if license_match else ""
            )
            component["properties"] = [
                {"name": "mlia:inventory-source", "value": source}
            ]
            components.append(component)


def _stage_package_sbom(hook: Any, build_data: dict, **extra: Any) -> None:
    """Generate the wheel SBOM once, preserving it in source distributions."""
    root = Path(hook.root)
    prepared = root / "sbom.cdx.json"
    project = hook.metadata.core
    document = create_sbom(
        name=project.raw_name,
        normalized_name=project.name,
        version=hook.metadata.version,
        description=project.description,
        license_expression=project.license_expression,
        urls=project.urls,
        **extra,
    )
    if (root / "PKG-INFO").is_file():
        saved = json.loads(prepared.read_text(encoding="utf-8"))
        if saved["metadata"]["component"]["version"] != hook.metadata.version:
            raise ValueError("Prepared SBOM version differs from package version")
        document = saved
    else:
        components = document.get("components", [])
        for source, target in build_data.get("force_include", {}).items():
            if str(source).endswith(".whl"):
                path = root / source
                before = len(components)
                with ZipFile(path) as wheel:
                    _sbom_wheel(wheel, str(target).removeprefix("src/"), components)
                components[before]["hashes"] = [
                    {
                        "alg": "SHA-256",
                        "content": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                ]
        runtime = tomllib.loads((root / "runtime/nx/pyproject.toml").read_text())
        estimator_version = next(
            (
                item.get("version")
                for item in runtime["tool"]["mlia"]["runtime"]["components"]
                if item["name"] == "Neural Technology Performance Estimator"
            ),
            None,
        )
        if not isinstance(estimator_version, str) or not estimator_version.strip():
            raise ValueError("Missing declared performance estimator version")
        components.append(
            _sbom_component(
                "graph-compiler-performance-estimator",
                estimator_version,
                "Arm GCPE EULA",
            )
        )
        cmake_cache = (root / VGF_BUILD_DIR / "CMakeCache.txt").read_text()
        for name, variable in (
            ("ai-ml-sdk-vgf-library", "VGF_LIBRARY_TAG"),
            ("FlatBuffers", "FLATBUFFERS_TAG"),
        ):
            match = re.search(rf"^{variable}:[^=]+=(\S+)$", cmake_cache, re.MULTILINE)
            if match is None:
                raise ValueError(f"Missing configured dependency version: {variable}")
            components.append(
                _sbom_component(
                    name,
                    re.sub(r"^v(?=\d)", "", match[1]),
                    "Apache-2.0",
                )
            )
        components.append(
            _sbom_component(
                "pybind11", distribution_version("pybind11"), "BSD-3-Clause"
            )
        )
        document["components"] = components
    components = document.get("components", [])
    unique: dict[tuple[str, str | None, str], dict[str, Any]] = {}
    for component in components:
        key = (
            component["name"].lower().replace("_", "-"),
            component.get("version"),
            json.dumps(component.get("hashes", []), sort_keys=True),
        )
        if key in unique:
            for prop in component.get("properties", []):
                if prop not in unique[key].setdefault("properties", []):
                    unique[key]["properties"].append(prop)
            continue
        component["bom-ref"] = (
            "component:" + hashlib.sha256(repr(key).encode()).hexdigest()
        )
        unique[key] = component
    document["components"] = list(unique.values())
    document["dependencies"] = [
        {
            "ref": document["metadata"]["component"]["bom-ref"],
            "dependsOn": [c["bom-ref"] for c in unique.values()],
        }
    ]
    document["compositions"] = [
        {
            "aggregate": "incomplete",
            "assemblies": [document["metadata"]["component"]["bom-ref"]],
        }
    ]
    hook._sbom_directory = TemporaryDirectory(prefix="mlia-sbom-")
    path = Path(hook._sbom_directory.name) / f"{hook.metadata.core.name}.cdx.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    if hook.target_name == "wheel":
        build_data.setdefault("sbom_files", []).append(str(path))
    else:
        build_data.setdefault("force_include", {})[str(path)] = "sbom.cdx.json"


class CustomBuildHook(BuildHookInterface):
    """Prepare runtime resources and include the package SBOM."""

    _sbom_directory: TemporaryDirectory[str]

    def initialize(self, version: str, build_data: dict) -> None:
        """Run existing runtime preparation before describing the wheel contents."""
        runtime_hook = runpy.run_path(
            str(Path(self.root) / "runtime/hatch_runtime.py")
        )["RuntimeBuildHook"]
        runtime_hook.initialize(self, version, build_data)
        _stage_package_sbom(self, build_data)

    def finalize(self, version: str, build_data: dict, artifact_path: str) -> None:
        """Remove the temporary SBOM after packaging."""
        self._sbom_directory.cleanup()
