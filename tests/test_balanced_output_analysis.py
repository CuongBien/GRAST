"""Separate operator binding and operand extraction from visible arithmetic errors."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "balanced_analysis",
    Path(__file__).resolve().parents[1] / "scripts/analyze_balanced_arithmetic_result.py",
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def annotate(text, correct=False, op="+", a=12, b=3):
    return analysis.annotate(
        [{"question_id": "q", "generated_text": text, "correct": correct, "verified": False}],
        [
            {
                "question_id": "q",
                "operands": [a, b],
                "operator": op,
                "template": "heldout",
                "regime": "fixture",
            }
        ],
    )[0]


def test_arithmetic_correct_for_wrong_operator_is_not_prompt_correct():
    r = annotate("B1 = 0. R1 = 12 - 3 = 9.")
    assert r["category"] == "operator_changed" and r["equation_arithmetic_correct"]
    assert r["opposite_column_style"]


def test_addition_commutation_is_not_an_operand_extraction_error():
    r = annotate("R1 = 3 + 12 = 15.", correct=True)
    assert r["category"] == "R1_and_final_correct" and r["operand_values_preserved"]
    assert not r["ordered_operands_preserved"]


@pytest.mark.parametrize(
    ("text", "correct", "category"),
    [
        ("R1 = 2 + 3 = 15.", True, "operands_changed"),
        ("R1 = 12 + 3 = 14.", False, "arithmetic_error"),
        ("R1 = 12 + 3 = 15.", False, "final_or_frame_error"),
        ("R1 = ; T3 = 15.", True, "unparsed_R1"),
    ],
)
def test_correct_final_does_not_hide_expression_error(text, correct, category):
    assert annotate(text, correct)["category"] == category


def test_missing_or_duplicate_predictions_are_rejected():
    with pytest.raises(ValueError):
        analysis.annotate([], [{"question_id": "q"}])
    with pytest.raises(ValueError):
        analysis.annotate([{"question_id": "q"}] * 2, [{"question_id": "q"}])


def test_paired_wording_keeps_the_same_ordered_expression():
    forms = ("r1", "first_second", "heldout_pair", "heldout_operands")
    refs = [{"question_id": f, "operator": "+", "operands": [30, 3], "template": f} for f in forms]
    ps = [{"question_id": f, "correct": f in forms[:2]} for f in forms]
    paired = analysis.paired_forms(ps[::-1], refs)
    assert paired["heldout_operands"]["+"] == {
        "expressions": 1,
        "r1_correct": 1,
        "target_form_correct": 0,
        "r1_correct_target_wrong": 1,
        "r1_wrong_target_correct": 0,
        "both_correct": 0,
    }
    assert paired["first_second"]["+"]["both_correct"] == 1


def test_partial_wording_pairs_cannot_be_reported_as_matched():
    refs = [{"question_id": "q", "operator": "+", "operands": [30, 3], "template": "r1"}]
    with pytest.raises(ValueError, match="every form"):
        analysis.paired_forms([{"question_id": "q", "correct": True}], refs)
