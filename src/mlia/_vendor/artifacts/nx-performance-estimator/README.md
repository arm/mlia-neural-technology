<!---
SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
SPDX-License-Identifier: LicenseRef-LICENSE
--->

# NX Performance Estimator Vendor Artifacts

Each platform archive contains its estimator executable at the archive root:

```text
graph-compiler-performance-estimator       # Linux
graph-compiler-performance-estimator.exe   # Windows
```

The applicable licence is packaged separately in
[`license_terms/license_agreement.txt`](license_terms/license_agreement.txt)
and is presented by the Python installer before it installs the executable.

This directory is the single maintained source for the estimator archives,
checksums, EULA and third-party notices. The runtime recipe reads these inputs
directly. Runtime archives and wheels contain generated copies for delivery;
do not maintain another licence text under `resources/runtimes`.

By accessing or using the software, documentation, or any other material made
available to you by Arm on this GitHub directory, including checksum manifests
and downloaded NX performance estimator artifacts (“Arm Deliverables”), you agree
to be bound by the terms of the Arm End User License Agreement or Open-Source
License (as applicable) (“License”) included in the component-level
[license_terms](license_terms/)
folder for each Arm Deliverable.

Use, modification and distribution of any Arm Deliverable is permitted only
to the extent expressly stated in the relevant License. Notwithstanding any
wording to the contrary in the relevant License, the Arm Deliverables are provided
by Arm solely for use with the relevant Arm SoC product.

For all Arm development tools licensed under the terms of the End User License
Agreement for Software Development Tools (“Arm Tools”), your attention is drawn
to the terms and conditions applicable to free-of-charge Arm Tools. Your use of
any Arm Tools shall be limited as set out therein.
