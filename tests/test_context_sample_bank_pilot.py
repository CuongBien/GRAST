"""Question selection is outcome-blind for the core; regression labels stay external."""

import copy
import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from llm_scratch.research.bank_schema import validate_questions

SPEC = importlib.util.spec_from_file_location(
    "context_pilot", Path(__file__).resolve().parents[1] / "scripts/context_sample_bank_pilot.py"
)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def source_rows():
    return [
        {
            "question_id": f"q-{band}-{a}-{b}-{op}-{form}",
            "regime": f"band{band}-{'add' if op == '+' else 'sub'}",
            "operands": [a + band * 10, b + band * 10],
            "operator": op,
            "template": form,
            "prompt": f"form {form}, {a} {op} {b}, band {band}",
            "prompt_length": "short",
        }
        for band in range(6)
        for a, b in ((2, 3), (3, 2), (4, 5), (5, 4))
        for op in ("+", "-")
        for form in ("r1", *[f"form{i}" for i in range(11)])
    ]


def test_core_balances_bands_operators_directions_and_forms_without_outcomes():
    refs = source_rows()
    chosen = pilot.choose_core(refs, 42)
    changed = copy.deepcopy(refs)
    for i, r in enumerate(changed):
        r.update(correct=i % 2 == 0, final_answer=str(i), reasoning="altered secret")
    assert [r["question_id"] for r in chosen] == [
        r["question_id"] for r in pilot.choose_core(changed[::-1], 42)
    ]
    assert len(chosen) == len({r["question_id"] for r in chosen}) == 24
    assert set(Counter(r["regime"] for r in chosen).values()) == {2}
    for op in ("+", "-"):
        subset = [r for r in chosen if r["operator"] == op]
        assert len({r["template"] for r in subset}) == 12
        assert sum(r["operands"][0] < r["operands"][1] for r in subset) == 6
    qs = [pilot.public_question(r) for r in chosen]
    validate_questions(qs)
    assert all(q["source"] == "context-development-pilot" for q in qs)
    assert not ({"final_answer", "correct", "panel", "reasoning", "template"} & qs[0].keys())


def test_missing_direction_is_rejected():
    with pytest.raises(ValueError, match="direction"):
        pilot.choose_core([r for r in source_rows() if r["operands"][0] < r["operands"][1]], 42)


def test_diagnostics_are_explicit_regressions_with_distinct_bases_first():
    refs = [dict(question_id=f"q{i}", operator="-", probe_base_id=f"b{i // 2}") for i in range(12)]
    old = [dict(question_id=r["question_id"], correct=True) for r in refs]
    new = [dict(question_id=r["question_id"], correct=i >= 10) for i, r in enumerate(refs)]
    selected = pilot.choose_diagnostics(refs, old, new, 42)
    assert len({r["probe_base_id"] for r in selected}) == 4
    assert all(int(r["question_id"][1:]) < 10 for r in selected)
    assert selected == pilot.choose_diagnostics(refs[::-1], old, new, 42)


@pytest.mark.parametrize(
    "answer, representative, expected", [("7", 0, True), ("8", 0, False), (None, None, False)]
)
def test_primary_requires_native_format_coverage_uses_prefix_and_cost_is_stored(
    answer, representative, expected
):
    scored = [
        dict(correct=False, numeric_exact=True, format_valid=False, joint_verified=False),
        dict(correct=True, numeric_exact=True, format_valid=True, joint_verified=True),
    ]
    d = dict(
        draws=1,
        answer=answer,
        representative_index=representative,
        observed_generated_tokens=123,
        history=[dict(top_votes=1)],
    )
    result = pilot.evaluate_prefix(scored, d, {"final_answer": "7"})
    assert result["numeric_majority_correct"] == expected
    assert not result["primary_representative_correct"]
    assert result["numeric_coverage"]
    assert not result["primary_coverage"] and not result["verified_coverage"]
    assert result["observed_generated_tokens"] == 123
    assert result["wrong_high_agreement"] == (answer == "8")


def test_metric_denominators_and_invalid_samples_are_preserved():
    flags = ("correct", "numeric_exact", "format_valid", "verified", "joint_verified")
    assert pilot.metric_counts([]) == {"n": 0, **dict.fromkeys(flags, 0)}
    values = [dict.fromkeys(flags, True), dict.fromkeys(flags, False)]
    assert pilot.metric_counts(values) == {"n": 2, **dict.fromkeys(flags, 1)}
