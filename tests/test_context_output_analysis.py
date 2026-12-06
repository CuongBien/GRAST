"""Locate visible contextual-stage changes without penalizing old source syntax."""

import importlib.util
from pathlib import Path

import pytest

from llm_scratch.context_arithmetic.data import whole
from llm_scratch.data.tokenizer import ByteBPETokenizer

SPEC = importlib.util.spec_from_file_location(
    "context_analysis",
    Path(__file__).resolve().parents[1] / "scripts/analyze_context_arithmetic_result.py",
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def reference(op="-"):
    return whole(83, 180, op, "gate", "r1", ByteBPETokenizer())


@pytest.mark.parametrize("op", ["+", "-"])
def test_correct_context_and_legacy_traces_are_distinct_valid_styles(op):
    ref = reference(op)
    assert analysis.visible_stages({"generated_text": ref["reasoning"], "correct": True}, ref) == {
        "style": "context",
        "first_difference": None,
    }
    assert analysis.visible_stages(
        {"generated_text": ref["digit_reasoning"], "correct": True}, ref
    ) == {"style": "legacy_or_other", "first_difference": None}


@pytest.mark.parametrize(
    "stage", ["A digits", "Order", "S", "H digits", "U0", "T0", "C", "Digits", "R1"]
)
def test_first_visible_changed_stage_is_not_inferred_from_final_alone(stage):
    ref = reference()
    names, parts, _ = analysis.stage_parts(ref["bridge_body"], "-")
    # Keep the stage marker and change its final scalar, simulating a wrong trace field.
    words = parts[stage].copy()
    words[-1] = "999."
    changed = "\n".join(" ".join(words if name == stage else parts[name]) for name in names)
    r = analysis.visible_stages({"generated_text": changed, "correct": True}, ref)
    assert r["first_difference"] == stage


def test_correct_trace_can_still_have_a_wrong_native_final():
    ref = reference()
    assert (
        analysis.visible_stages({"generated_text": ref["reasoning"], "correct": False}, ref)[
            "first_difference"
        ]
        == "native_final"
    )
    extra = "unexpected " + ref["bridge_body"]
    assert (
        analysis.visible_stages({"generated_text": extra, "correct": True}, ref)["first_difference"]
        == "extra_or_noncanonical_format"
    )


def test_case_pairs_use_only_the_single_label_case_intervention():
    refs = []
    ps = []
    for form in ("fields_noun_first_lr", "lower_fields_noun_first_lr"):
        r = whole(71, 81, "-", "gate", form, ByteBPETokenizer())
        refs.append(r)
        ps.append(
            {
                "question_id": r["question_id"],
                "question": r["prompt"],
                "interpretation_correct": True,
                "correct": True,
                "predicted_answer": "-10",
                "format_valid": True,
                "generated_ids": [1, 2],
            }
        )
    result = analysis.casing_pairs(ps, refs)
    assert result["paired_context_trials"] == result["exact_generated_ids"] == 1
    ps[1]["question"] += " extra"
    with pytest.raises(ValueError, match="more than"):
        analysis.casing_pairs(ps, refs)


def test_paired_gains_and_regressions_keep_question_identity():
    old = [{"question_id": str(i), "correct": v} for i, v in enumerate((True, False, True, False))]
    new = [{"question_id": str(i), "correct": v} for i, v in enumerate((False, True, True, False))]
    assert analysis.changes(old, new[::-1]) == {
        "questions": 4,
        "both_correct": 1,
        "newly_correct": 1,
        "regressed": 1,
        "both_wrong": 1,
    }
    with pytest.raises(ValueError):
        analysis.changes(old, new + [new[0]])
