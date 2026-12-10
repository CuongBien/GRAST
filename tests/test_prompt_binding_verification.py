"""Paired deltas and role reversal cannot be confused with numerical difficulty."""

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "binding_verification", Path(__file__).resolve().parents[1] / "scripts/verify_prompt_binding.py"
)
verification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verification)


def test_paired_counts_keep_fixes_and_regressions_separate():
    assert verification.paired_counts(
        [(True, True), (True, False), (False, True), (False, False)]
    ) == {
        "paired_context_trials": 4,
        "from_correct": 2,
        "to_correct": 2,
        "fixed": 1,
        "regressed": 1,
        "both_correct": 1,
        "both_wrong": 1,
    }


def test_reversed_subtraction_uses_logical_roles_not_first_mentioned_number():
    ref = {"operator": "-", "operands": [23, 17]}
    assert verification.reversed_subtraction({"generated_text": "R1 = 17 - 23 = -6."}, ref)
    assert not verification.reversed_subtraction({"generated_text": "R1 = 23 - 17 = 6."}, ref)
    assert not verification.reversed_subtraction({"generated_text": "R1 = 17 + 23 = 40."}, ref)
    assert not verification.reversed_subtraction(
        {"generated_text": "R1 = 17 - 23 = -6."}, ref | {"operator": "+"}
    )
