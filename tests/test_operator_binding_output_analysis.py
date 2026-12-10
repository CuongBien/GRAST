"""Interpretation agreement is separate from arithmetic and addition commutativity."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "binding_analysis",
    Path(__file__).resolve().parents[1] / "scripts/analyze_operator_binding_result.py",
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def fixture(text, op="-", interpreted=True, correct=False):
    r = {
        "question_id": "q",
        "operands": [71, 81],
        "operator": op,
        "template": "fields_noun_last_rl",
        "regime": "medium-medium-sub",
    }
    p = {
        "question_id": "q",
        "generated_text": text,
        "correct": correct,
        "verified": correct,
        "interpretation_present": interpreted,
        "interpretation_correct": False,
    }
    return r, p


def test_correct_interpretation_does_not_hide_a_later_arithmetic_error():
    r, p = fixture("Op = -; A = 71; B = 81.\nR1 = 71 - 81 = -11.")
    p["interpretation_correct"] = True
    a = analysis.annotate([p], [r])[0]
    assert a["interpretation_correct"] and a["operand_values_preserved"]
    assert not a["equation_arithmetic_correct"] and a["category"] == "arithmetic_error"


def test_reversed_interpretation_and_R1_are_visible():
    r, p = fixture("Op = -; A = 81; B = 71.\nR1 = 81 - 71 = 10.")
    a = analysis.annotate([p], [r])[0]
    assert a["interpretation_roles_reversed"] and a["subtraction_R1_reversed"]
    assert a["interpretation_operator_correct"] and not a["interpretation_ordered_roles_correct"]


def test_source_without_new_prefix_can_still_have_correct_arithmetic():
    r, p = fixture("R1 = 71 - 81 = -10.", interpreted=False, correct=True)
    a = analysis.annotate([p], [r])[0]
    assert not a["interpretation_present"] and a["correct"] and a["equation_arithmetic_correct"]


def test_commuted_addition_is_not_an_operand_value_failure():
    r, p = fixture("Op = +; A = 81; B = 71.\nR1 = 81 + 71 = 152.", op="+", correct=True)
    a = analysis.annotate([p], [r])[0]
    assert a["operand_values_preserved"] and not a["ordered_operands_preserved"]
    assert a["category"] == "R1_and_final_correct" and not a["interpretation_correct"]


def test_analysis_rejects_archived_flags_that_disagree_with_text():
    r, p = fixture("R1 = 71 - 81 = -10.", correct=True)
    with pytest.raises(ValueError, match="parser"):
        analysis.annotate([p], [r])


def test_persistent_form_count_does_not_hide_unparsed_answers():
    refs = []
    ps = []
    for i, form in enumerate(analysis.TRAIN_FORMS):
        refs.append(
            {"question_id": str(i), "operands": [71, 81], "operator": "-", "template": form}
        )
        ps.append(
            {
                "question_id": str(i),
                "correct": False,
                "interpretation_correct": True,
                "predicted_answer": None if i else "10",
            }
        )
    result = analysis.persistent_errors(ps, refs)
    assert len(result) == 1 and result[0]["wrong_finals"] == 16
    assert result[0]["wrong_final_distribution"] == {"10": 1, "<unparsed>": 15}
