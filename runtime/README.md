<!---
SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
SPDX-License-Identifier: Apache-2.0
--->

# NX runtime

The NX execution profiles pair the [VGF reader](vgf-reader/pyproject.toml)
with the [NX estimator](nx/pyproject.toml). The reader supplies `vgf/read`,
which decodes each graph segment with its pinned binding. The estimator supplies
`nx/prepare` for TOSA conversion and `nx/execute` for running GCPE on the
prepared segments. Both compatibility and performance consume the same results.

The [provider build hook](hatch_runtime.py) defines the shared stages and emits
a standalone profile for each input pipeline. VGF capture profiling selects
only the reader. ETRecord profiling also uses the PyTorch artifact reader.

`uv build` embeds verified worker wheels and manifests in the frontend provider.
MLIA installs each selected runtime in its own environment on first use.
