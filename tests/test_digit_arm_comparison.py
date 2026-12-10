"""Do not pool different cohorts or silently accept unmatched comparison settings."""

import copy
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "arm_comparison",
    Path(__file__).resolve().parents[1] / "scripts/compare_digit_subtraction_arms.py",
)
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


@pytest.mark.parametrize("section", comparison.SHARED_CONFIG)
def test_each_shared_setting_must_match(section):
    left = {key: {"value": 1} for key in comparison.SHARED_CONFIG}
    right = copy.deepcopy(left)
    left["execution"] = {"run": "digit"}
    right["execution"] = {"run": "control"}
    comparison.match_configs(left, right)
    right[section]["value"] = 2
    with pytest.raises(ValueError, match=section):
        comparison.match_configs(left, right)


def test_paired_counts_use_question_identity_not_position():
    refs = [{"question_id": str(i)} for i in range(4)]

    def rows(flags):
        return [{"question_id": str(i), "correct": v, "verified": v} for i, v in enumerate(flags)]

    digit = rows([True, True, False, False])
    control = rows([True, False, True, False])
    assert comparison.paired_wins(digit, control[::-1], refs) == {
        "questions": 4,
        "both_correct": 1,
        "digit_only_correct": 1,
        "control_only_correct": 1,
        "both_wrong": 1,
    }


@pytest.mark.parametrize(
    "predictions",
    [
        [],
        [{"question_id": "q", "correct": True, "verified": True}] * 2,
        [{"question_id": "another", "correct": True, "verified": True}],
        [{"question_id": "q", "correct": 1, "verified": True}],
        [{"question_id": "q", "correct": False, "verified": True}],
    ],
)
def test_invalid_counts_ids_or_flags_are_rejected(predictions):
    with pytest.raises(ValueError):
        comparison.index_predictions(predictions, [{"question_id": "q"}])


def test_operator_groups_keep_distinct_denominators():
    refs = [
        {"question_id": "a", "operator": "+"},
        {"question_id": "b", "operator": "-"},
        {"question_id": "c", "operator": "-"},
    ]
    predictions = [
        {"question_id": k, "correct": v, "verified": v}
        for k, v in (("a", True), ("b", True), ("c", False))
    ]
    result = comparison.factor_table({"digit": predictions}, refs, "operator")
    assert result["+"]["digit"]["accuracy"] == 1
    assert result["-"]["digit"]["questions"] == 2 and result["-"]["digit"]["accuracy"] == 0.5
    with pytest.raises(ValueError, match="empty"):
        comparison.metric([])
