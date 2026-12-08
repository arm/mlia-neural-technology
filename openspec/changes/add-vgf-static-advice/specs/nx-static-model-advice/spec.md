<!--
SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
SPDX-License-Identifier: Apache-2.0
-->

# Spec Delta

## Purpose

Provide actionable NX optimization advice from static VGF model structure,
linked to the affected operations in compatibility and performance reports.

## ADDED Requirements

### Requirement: Visit instructions with bounded file access

The VGF instruction visitor SHALL visit each segment's SPIR-V instructions in
model-sequence order, excluding module headers. It SHALL provide the segment
index and independently owned instruction bytes without copying the whole file.
Shared modules SHALL be visited for each referencing segment.

#### Scenario: Independent segment identities

- **WHEN** two segments reference a SPIR-V module containing the same result IDs
- **THEN** callbacks receive those instructions separately for each segment index
- **AND** retained instruction bytes remain usable after visitation completes

#### Scenario: Invalid input

- **WHEN** the input is empty, a segment lacks SPIR-V code, or a module header or instruction length is invalid
- **THEN** visitation raises a descriptive error rather than processing invalid bytes

#### Scenario: Callback failure

- **WHEN** a callback raises an exception
- **THEN** visitation propagates the exception to its caller

### Requirement: Avoid interpreting tensor payloads as shapes

Static advice analysis SHALL resolve tensor dimensions through integer shape
arrays and their scalar constant references. It SHALL NOT expand tensor constant
payloads into Python shape collections. Missing shape information SHALL NOT be
replaced with invented dimensions.

#### Scenario: Quantized weight tensor

- **WHEN** an integer tensor constant contains many scalar constant references
- **THEN** its payload is not treated as a shape vector
- **AND** its declared tensor type can still supply its shape for advice

### Requirement: Recommend CONV2D depth alignment

For CONV2D with known positive four-dimensional weights, analysis SHALL recommend
input and output channel counts divisible by 64 for kernel area 1, by 32 for
areas 2 through 3, by 16 for areas 4 through 7, and by 8 for areas 8 and above.
It SHALL emit a single record containing only the recommendations that apply.

#### Scenario: Both depths need alignment

- **WHEN** a 3-by-3 kernel has input and output depth 5
- **THEN** one advice record identifies both depths and recommends multiples of 8

#### Scenario: Aligned or unresolved convolution

- **WHEN** both depths meet the alignment rule, or any weight dimension is missing, zero, or negative
- **THEN** no depth-alignment advice is emitted for that operation

### Requirement: Recommend regular convolution for shallow depthwise inputs

For depthwise CONV2D with a known four-dimensional weight shape and input depth
from 1 through 3, analysis SHALL recommend considering regular CONV2D for hardware
utilization. It SHALL emit no such advice when input depth is unknown, non-positive,
or at least 4.

#### Scenario: Shallow feature map

- **WHEN** a depthwise operation has input depth 2
- **THEN** its advice suggests considering regular CONV2D

#### Scenario: Sufficient depth

- **WHEN** a depthwise operation has input depth 4
- **THEN** no shallow-depth advice is emitted

### Requirement: Recommend regular convolution for a depthwise-pointwise pair

Analysis SHALL detect a depthwise 3-by-3 convolution whose result feeds a 1-by-1
CONV2D in the same segment, directly or through connected RESCALE operations.
When the 1-by-1 CONV2D has known positive weights and fewer than 64 output
channels, analysis SHALL recommend considering a normal 3-by-3 convolution and
link the advice to the 1-by-1 CONV2D. The output-channel count is the first
dimension of that CONV2D's weight shape, [output, height, width, input].

#### Scenario: Below the output-channel threshold

- **WHEN** the 1-by-1 CONV2D has 63 output channels and consumes a qualifying depthwise result, directly or through RESCALE
- **THEN** the advice identifies the pair and recommends considering a normal 3-by-3 convolution

#### Scenario: At the output-channel threshold

- **WHEN** the 1-by-1 CONV2D has 64 output channels and consumes a qualifying depthwise result
- **THEN** no depthwise-pointwise recommendation is emitted for that pair

### Requirement: Identify large skip connections

Analysis SHALL identify a skip edge when a merge directly consumes a TOSA result
that is also reachable backwards through another operation input. It SHALL emit
advice only when the bypassed result's known size exceeds 131072 bytes. Advice
SHALL identify the endpoints and size, warn of potential poor cache utilization,
and link to the merge operation.

#### Scenario: Large alternate path

- **WHEN** a merge consumes A and B, B depends directly or transitively on A, and A produces 184320 bytes
- **THEN** advice identifies the skip from A to the merge and warns about large skip connections

#### Scenario: No qualifying skip

- **WHEN** inputs are independent, only share an ancestor, or the bypassed size is unknown or at most 131072 bytes
- **THEN** no skip-connection advice is emitted

#### Scenario: Constant operands are not operations

- **WHEN** candidate paths include weight, shape, or other non-operation operand IDs
- **THEN** these IDs are excluded from traversal and cannot establish a skip connection
- **AND** the stored operand relationships remain unchanged

### Requirement: Match parallel branches conservatively

Parallel-branch signatures SHALL compare supported scalar floating-point
attributes by width and exact encoded value, independent of their result IDs.
A supported branch path SHALL have exactly one tensor operand use at every
branch result. References from parsed and unparsed TOSA operations, including
weight and bias operands and repeated uses within one operation, SHALL count.
An OpGraphSetOutputARM reference to a branch result SHALL also count as a use.
Only supported data-input edges SHALL extend the matched path.

#### Scenario: Equal floating-point CLAMP limits

- **WHEN** corresponding CLAMP limits have equal encoded floating-point values under different result IDs
- **THEN** the limits do not prevent otherwise identical branches from matching
- **AND** different limits do not match

#### Scenario: Additional unparsed TOSA consumer

- **WHEN** a branch result feeds both its matched path and an unparsed TOSA operation
- **THEN** that branch is not treated as a single-use path to the join
- **AND** an unparsed consumer of the shared fork does not invalidate otherwise matching branches

#### Scenario: Secondary use by a parsed TOSA operation

- **WHEN** a branch result also supplies a parsed CONV2D weight or bias, or appears twice in one CONCAT
- **THEN** that branch is not treated as a single-use path to the join
- **AND** ordinary branches with distinct learned weights remain eligible

#### Scenario: Exported branch result

- **WHEN** a result within a supported branch path also supplies a graph output
- **THEN** that branch is not treated as a single-use path to the join
- **AND** exporting the shared fork or join alone does not invalidate the match

### Requirement: Gather advice across graph segments

Performance and compatibility analysis SHALL gather advice from every prepared
graph segment, including segments produced by TOSA conversion, and SHALL NOT
analyze skipped compute segments for advice. Advice identities SHALL preserve
the original segment namespace even when generated files use local segment zero.

#### Scenario: Reused result IDs in split files

- **WHEN** two prepared graph files both contain a qualifying operation with result ID 42
- **THEN** performance and compatibility advice IDs distinguish their original segments
- **AND** direct VGF entity references use the corresponding original segment indexes

### Requirement: Attribute converted TOSA advice to source entities

For converted TOSA compatibility, advice SHALL resolve VGF operation debug labels
to prepared TOSA source locations, using decoded provenance display labels when
an exact match is absent. Unmatched labels SHALL NOT invent source attribution.

#### Scenario: Direct or structured source label

- **WHEN** an operation debug label directly matches a prepared source location or its decoded display label matches
- **THEN** the advice is linked to that TOSA source entity rather than a VGF-only ID

#### Scenario: Missing source mapping

- **WHEN** a VGF advice operation cannot be mapped to a TOSA source entity
- **THEN** its standardized advice is omitted

### Requirement: Publish advice only for NX regions

Standardized compatibility and performance results SHALL publish advice only
when its affected entities exist in the result. A multi-operation region SHALL
require every computational operation to be exclusively NX placed. An unplaced
source operation may inherit NX placement from its parent performance group and
chain. This inference SHALL use retained performance-containment parents only;
`nn_module` and `code_stack` provenance parents SHALL NOT veto an NX lineage or
establish one on their own. A parallel-branch record MAY also link its
explicitly identified structural join when every computational branch operation
is exclusively NX placed. For converted TFLite compatibility, that join SHALL
use a result-local converted entity without an added support check or invented
TFLite provenance.
Each published record SHALL carry its advice ID, performance category, info
severity, message, and affected entity IDs. EE, mixed NX/EE, unrelated unplaced,
missing, and unlinked region entities SHALL prevent publication. Existing
single-entity compatibility advice may retain NX/EE placement evidence.
Performance results SHALL use shader debug labels as EE placement evidence even
when an affected source operation also appears in an NX chain or is an otherwise
eligible structural join. This evidence SHALL be scoped to its graph segment.
Parallel-branch matching SHALL accept any recorded TOSA operation result as a
fork candidate and include a TOSA fork in the affected region for placement
validation. Graph inputs SHALL remain unlinked.

#### Scenario: TOSA fork outside the supported branch operations

- **WHEN** a TOSA producer such as pooling feeds two matching supported branches
- **THEN** the detector identifies the parallel region and links the fork in its advice
- **AND** EE or mixed placement of the fork prevents publication

#### Scenario: Mixed placements

- **WHEN** a multi-operation advice region includes an EE, NX/EE, or unrelated unplaced operation
- **THEN** the region advice is omitted

#### Scenario: Structural CONCAT join

- **WHEN** similar branches are placed on NX and their CONCAT join is an existing unplaced structural operation
- **THEN** performance and compatibility advice link the branch operations and the join
- **AND** a converted TFLite compatibility result does not count that join as a separately assessed operator

#### Scenario: Shader-placed source in a performance region

- **WHEN** a structural join or an NX-chain branch also maps to a shader operation in the same segment
- **THEN** performance advice linking that source operation is omitted
- **AND** advice for unrelated NX sources or another segment remains eligible

#### Scenario: Grouped NX source with provenance parents

- **WHEN** a source operation belongs to an NX performance group and also has unplaced module or code-stack parents
- **THEN** performance advice for that source remains eligible unless shader placement identifies it as EE
- **AND** a source with only provenance parents remains ineligible

### Requirement: Preserve backend advice without a generic fallback

Neural Technology data collection SHALL forward backend-produced advice without
injecting the generic performance-metrics suggestion. An empty advice list SHALL
be valid when no attributable NX optimization advice applies.

#### Scenario: Python API forwarding

- **WHEN** the performance backend returns a standardized advice list
- **THEN** the Python API preserves that list without adding `performance_metrics`
