<!---
SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
SPDX-License-Identifier: Apache-2.0
--->

# NX runtime

The package definition is [nx/pyproject.toml](nx/pyproject.toml).
`nx/execute` accepts TOSA or VGF models and returns compatibility evidence and performance databases.

`uv build` embeds the worker wheel in the plugin. MLIA installs it and its
requirements in a separate environment on first use. Its version matches the
plugin wheel. Update the package requirements and canonical vendor inputs when
changing the toolchain.

The worker implementation is [NX worker](../src/mlia/backend/nx_performance_estimator/worker.py).
