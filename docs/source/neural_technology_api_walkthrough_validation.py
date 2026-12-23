# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Check walkthrough results in the notebook kernel's final CI cell."""

# Suppress Ruff and mypy undefined-name errors for variables supplied by
# preceding notebook cells.
# ruff: noqa: F821
# mypy: disable-error-code="name-defined"


def validate_analysis(category: str, output: dict | None) -> None:
    """Require nonempty, successful results for the requested analysis."""
    assert output is not None, f"No {category} output returned; see notebook logs"
    results = [
        result for result in output.get("results", []) if result["kind"] == category
    ]
    assert results, f"No {category} results returned"
    assert all(result["status"] == "ok" for result in results), results


validate_analysis("compatibility", module_result)
