---
# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
sidebar_position: 8
---

# Development

## Installed-runtime tests

Build the wheel with `uv build --wheel`, then run from the repository root in
a separate frontend environment:

```bash
uv venv --python 3.12 report/runtime-frontend
uv pip install --python report/runtime-frontend/bin/python dist/*.whl pytest
uv run --no-project --python report/runtime-frontend/bin/python python -m pytest \
  -c tests/e2e/pytest.ini tests/e2e --model MODEL.vgf \
  --basetemp=report/runtime-e2e
```

This checks runtime execution and frontend dependency isolation. The separate
pytest configuration uses the installed wheel and excludes unit-test fixtures
and coverage settings. Normal unit-test runs do not collect these tests.

## What counts as development in this repo

This repository owns the Neural Technology target plus the NX-oriented backend
path. Development here often crosses target profiles, estimator configuration,
conversion integration, and resource files used by the analysis flow.

## Local setup

Use `uv` to create and sync the development environment:

```bash
uv sync --group dev
```

If you only need the test stack:

```bash
uv sync --group test
```

## Common commands

Run the quick CI-aligned test suite:

```bash
uv run pytest -m "not slow" tests/
```

Run the full test suite:

```bash
uv run pytest tests/
```

Run repository checks:

```bash
uv run pre-commit run --all-files
```

Build the package:

```bash
uv build
```

## PyTorch converter and ETDump compatibility

CI installs the `executorch` extra and the `test` dependency group in one
environment, checks the installed requirements, and runs both converter and
profiling regression tests. Reproduce the installation with:

```bash
uv sync --extra executorch --group test
uv pip check
```

Run the combined integration test separately from the TensorFlow test fixtures:

```bash
MLIA_REQUIRE_PYTORCH_E2E=1 uv run --no-sync pytest -o addopts="" --noconftest tests/test_executorch_converter_integration.py
```

The test exports a real PyTorch module through the converter plugin, executes
its portable PTE, and verifies standardized MLIA output from the generated
ETRecord and a serialized ETDump containing controlled timing samples. Runtime
wheel builds do not need on-device event tracing enabled. Missing converter
packages fail the CI test; outside this job, the optional test can be skipped.
The existing quick test job continues to enforce the repository coverage target.

## What usually changes together

When you update one of these areas, review the adjacent layers as well:

- Target profiles and target logic.
- Estimator configuration parsing.
- Conversion backend integration.
- Resource files under `src/mlia/resources/`.
- Output, provenance, and troubleshooting docs for estimator and measured-data
  workflows.

## Good review questions

Before you consider a change complete, ask:

- Does the target still appear correctly through `mlia target list`?
- Do backend-specific CLI options still behave as documented?
- Did estimator config changes affect the documented examples?
- If conversion is involved, does the end-to-end workflow still make sense?
- Do estimator and measured-data results retain compatible entities,
  aggregations, totals, and warnings?

## Runtime boundary actions

Application code must not directly launch external processes, invoke registered
model transformers, perform runtime network access, install packages, or mutate
the filesystem. Neural Technology-specific actions must go through a gateway in
`mlia.nx_utils.boundaries`, using Core `mlia.utils.boundaries` gateways where
appropriate.

Notice-worthy actions such as model transformation and converter or estimator
execution must call `log_boundary_action()` immediately before the action.
Documented user-requested output, temporary resources, and derived output beneath
an already-announced operation still use a boundary gateway but do not need a
separate notice.

To add a runtime boundary operation, add an intention-revealing gateway and tests
for its behavior. Reviewers must manually verify, with LLM assistance where
useful, that runtime effects remain inside the boundary package and required
notices execute before their actions on every path. Build hooks, CI workflows,
pre-commit tooling, and tests are outside this runtime policy.

## Documentation expectations

When profiles, input formats, backend options, capture schemas, or provenance
rules change, update this repo's docs so estimator and measured-data behaviour
remain understandable on their own.
