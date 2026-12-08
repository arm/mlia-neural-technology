<!--
SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
SPDX-License-Identifier: Apache-2.0
-->

# Tasks

This checklist distinguishes implemented behavior from remaining regression
coverage. Checked items were verified against the branch diff or the test run
recorded below.

## 1. Instruction Visitation And Metadata

- [x] 1.1 Add read-only mapped VGF visitation with independent instruction bytes and segment indexes; verify the implementation against the visitor contract in the spec and its docstring.
- [ ] 1.2 Add real-VGF visitor tests for shared modules, multiple segments, retained callback bytes, malformed instructions, and callback failures; verify with the focused VGF test module.
- [x] 1.3 Track scalar constants, integer-array shapes, tensor sizes, and operand IDs per segment; verify the synthetic CONV2D instruction stream test and document the metadata design.
- [ ] 1.4 Add a regression proving large integer tensor composites are not traversed or stored as shape payloads while shape metadata remains available; verify it fails without the type guard and passes with it.

## 2. Static Advice Rules

- [x] 2.1 Implement kernel-area-dependent CONV2D alignment advice; verify aligned, misaligned, zero, and negative dimensions with `test_conv2d_advice` and document the factors in the spec.
- [x] 2.2 Implement shallow depthwise advice for input depths one through three; verify depth boundaries and missing/invalid shapes with `test_depthwise_conv2d_advice`.
- [x] 2.3 Detect skip edges above 128 KiB without mutating operands or traversing constants; verify direct, multi-hop, threshold, shared-ancestor, and constant-operand cases with `test_skip_connection_advice`.
- [x] 2.4 Preserve existing advice and derive segment-scoped IDs; verify the parameterized `test_performance_advice` cases.
- [x] 2.5 Document that the depthwise 3-by-3 to pointwise 1-by-1 recommendation uses the pointwise CONV2D output-channel count; verify the 63/64 boundary in `test_depthwise_to_pointwise_advice_follows_connected_rescale`.

## 3. Integration And Entity Attribution

- [x] 3.1 Gather performance advice from each prepared graph through `_add_segment_advice`; verify repeated local result IDs, non-contiguous segment indexes, skipped compute segments, and unlinked records in performance tests (29 passed on 2026-10-20).
- [x] 3.2 Gather compatibility advice from each prepared VGF and TOSA-converted segment; verify existing multi-segment compatibility scenarios and original-segment advice IDs.
- [x] 3.3 Resolve direct and structured compiler labels into TOSA entity IDs; verify mapped and unmatched labels in `test_tosa_compatibility_scenarios` for both input formats.
- [x] 3.4 Filter serialized advice to existing NX-only entities; verify compatibility placement scenarios, standardized performance advice assertions, and schema validation.
- [x] 3.5 Remove generic advice injection and preserve backend advice through the API; verify `test_run_advisor_performance_routes_backend_options` and document the empty-list migration behavior.

## 4. Integration Validation

- [x] 4.1 Run the advice, compatibility, performance, and Python API test modules together; verified 133 passed and 1 skipped on 2026-10-19 using `uv run --no-sync pytest --no-cov -q`.
- [x] 4.2 Validate the new Markdown directly with the configured PyMarkdown rules, YAML with the pre-commit hook, and SPDX headers by inspection; `openspec validate add-vgf-static-advice --strict` passes.

## 5. Parallel Branch Structural Join Follow-up

- [x] 5.1 Mark the join in parallel-branch advice and preserve its identity through performance segment and compatibility TOSA mappings.
- [x] 5.2 Publish a parallel region with an explicit unplaced structural join only when its computational branches are exclusively NX placed; keep the join linked in both result modes.
- [x] 5.3 Represent a mapped TFLite structural join as an unplaced converted entity without a support check or original TFLite provenance.
- [x] 5.4 Verify the baseline, two-ADD, two-CONCAT, and three-CONCAT models in performance and compatibility CLI runs; run focused and non-slow tests.

## 6. PR Review Follow-up

- [x] 6.1 Restore the MLIA Core 0.14 floor in project and build requirements.
- [x] 6.2 Preserve segment-scoped shader source placement and exclude linked EE or mixed sources from performance advice, including structural joins.
- [x] 6.3 Verify NX-only, EE join, mixed branch, unrelated EE, and cross-segment advice behavior; run relevant tests and build validation (40 performance tests and 859 non-slow tests passed; `uv build` and changed-file pre-commit passed on 2026-12-01).
- [ ] 6.4 Complete IP review and apply the `checked-and-approved` label through the authorized reviewer before release.
- [x] 6.5 Infer placement through performance-containment parents while retaining the EE veto; verify grouped sources with module and code-stack parents in standardized output (859 non-slow tests passed; `uv build` and changed-file pre-commit passed on 2026-12-01).
- [x] 6.6 Accept all recorded TOSA result IDs as parallel forks and link computational forks for placement validation; verify unsupported producer detection, NX/EE fork placement, and graph-input exclusion (198 focused and 861 non-slow tests passed; `uv build` and changed-file pre-commit passed on 2026-12-02).
- [x] 6.7 Compare scalar floating-point CLAMP limits by encoded value across IDs; verified equal 32/64-bit values match and unequal values do not.
- [x] 6.8 Count uses from unparsed TOSA operations before accepting a single-use branch path; verified extra uses at intermediate and terminal results while preserving unrelated fork consumers (80 advice tests and 867 non-slow tests passed; changed-file pre-commit passed on 2026-12-03).
- [x] 6.9 Count all tensor operand uses from parsed TOSA operations, including weight, bias, and repeated operands; verified single-use path behavior while preserving ordinary parallel matches (85 advice tests and 872 non-slow tests passed; changed-file pre-commit passed on 2026-12-04).
- [x] 6.10 Count graph-output uses of branch results without rejecting exports of the fork or join; verified intermediate and terminal branch outputs (89 advice tests and 876 non-slow tests passed; changed-file pre-commit passed on 2026-12-04).

The repository-wide REUSE hook still fails on pre-existing untracked model and
capture files without license metadata. None of the new OpenSpec artifacts are
reported as missing copyright or licensing information.

## Workflow follow-up

- Review and complete the pending regression coverage before archival.
- Use `/opsx:apply add-vgf-static-advice` when ready to address the remaining tasks.
