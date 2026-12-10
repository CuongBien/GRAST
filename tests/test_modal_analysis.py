"""Finite-prefix stability, analytical phi oracles and paired factor controls."""

import copy

import pytest
import test_benchmark_metrics
import test_policy_replay

from llm_scratch.research.modal_analysis import (
    analyze_groups,
    distribution_path,
    error_row,
    factor_ablations,
    pair_summary,
    paired_deltas,
)


def test_stability_checks_unregistered_intermediate_prefixes_and_invalid_is_not_a_mode():
    group = test_policy_replay.observation(["4", "8", "8", "4"])
    path = distribution_path(group, [1, 2, 4])
    assert [r["prediction"] for r in path] == ["4"] * 3
    assert [r["winner_stable_through_observed_max"] for r in path] == [False, False, True]
    assert [r["new_unique_answers"] for r in path] == [1, 1, 0]
    assert path[-1]["modal_share"] == 0.5 and path[-1]["modal_margin"] == 0
    assert path[-1]["normalized_entropy_including_invalid"] == 0.5
    invalid = distribution_path(test_policy_replay.observation([None] * 4), [1, 4])[-1]
    assert invalid["prediction"] is None and invalid["unique_valid_answers"] == 0
    assert invalid["invalid_fraction"] == 1 and invalid["entropy_nats_including_invalid"] == 0
    assert not invalid["winner_stable_through_observed_max"]
    # Declaring K=2 must not inspect the suffix, even in a retrospective analysis.
    assert distribution_path(group, [1, 2])[-1]["winner_stable_through_observed_max"]


@pytest.mark.parametrize("opposite,phi,joint", [(False, 1, 0.5), (True, -1, 0)])
def test_phi_matches_hand_computed_perfect_positive_and_negative_associations(opposite, phi, joint):
    left = ["4", "4", "8", "8"]
    right = ["8", "8", "4", "4"] if opposite else left
    rows = [
        error_row(str(i), "easy", a, b, "4")
        for i, (a, b) in enumerate(zip(left, right, strict=True))
    ]
    result = pair_summary(rows)
    assert result["error_phi"] == phi and result["joint_error_rate"] == joint
    assert result["same_wrong_answer_rate"] == joint
    assert result["unique_questions"] == result["paired_trials"] == 4


def test_constant_errors_have_undefined_phi_and_invalid_pairs_do_not_count_as_same_answer():
    rows = [error_row("a", "easy", "8", "8", "4"), error_row("b", "easy", None, None, "4")]
    result = pair_summary(rows)
    assert result["error_phi"] is None
    assert result["error_phi_status"] == "undefined_constant_error_indicator"
    assert result["joint_error_rate"] == 1 and result["same_wrong_answer_rate"] == 0.5
    weighted = pair_summary([rows[0], rows[0], rows[1]])
    assert weighted["same_wrong_answer_rate"] == 0.5  # Questions have equal weight.


def test_k_ablation_uses_paired_questions_seeds_and_signed_deltas():
    result = analyze_groups(
        test_benchmark_metrics.fixture_groups(), {"a": "4", "b": "4"}, [1, 2, 4]
    )
    contrast = next(
        r
        for r in result["k_ablations"]
        if r["scope"] == "overall" and r["left_k"] == 1 and r["right_k"] == 4
    )
    assert contrast["unique_questions"] == 2 and contrast["paired_trials"] == 4
    assert contrast["coverage_delta"] == 0.75 and contrast["majority_accuracy_delta"] == 0.5
    assert contrast["candidate_accuracy_delta"] == 0.25 and contrast["prefix_tokens_delta"] == 12
    assert contrast["gained_majority_rate"] == 0.5 and contrast["lost_majority_rate"] == 0
    left = [r for r in result["benchmark_trials"] if r["k"] == 1]
    right = [r for r in result["benchmark_trials"] if r["k"] == 4]
    with pytest.raises(ValueError, match="matched question-seed"):
        paired_deltas(left, right[:-1])
    changed = copy.deepcopy(right)
    changed[0]["reference"] = "9"
    with pytest.raises(ValueError, match="references/strata"):
        paired_deltas(left, changed)


def test_factor_comparison_accepts_one_factor_and_rejects_confounding_controls():
    trials = analyze_groups(test_benchmark_metrics.fixture_groups(), {"a": "4", "b": "4"}, [1, 4])[
        "benchmark_trials"
    ]
    a = {
        "descriptor": {
            "collection_id": "a",
            "checkpoint_id": "cp",
            "checkpoint_sha256": "a" * 64,
            "temperature": 0.8,
            "controls": {"cohort": "same", "precision": "float32"},
        },
        "trials": trials,
    }
    b = copy.deepcopy(a)
    b["descriptor"].update(collection_id="b", temperature=1.0)
    audit, contrasts = factor_ablations([a, b], [1, 4])
    assert audit[0]["status"] == "controlled" and len(contrasts) == 6
    assert all(r["majority_accuracy_delta"] == 0 for r in contrasts)
    b["descriptor"]["controls"]["precision"] = "float16"
    audit, contrasts = factor_ablations([a, b], [1, 4])
    assert not contrasts and audit[0]["changed_controls"] == ["precision"]
    b["descriptor"]["controls"]["precision"] = "float32"
    b["descriptor"]["checkpoint_sha256"] = "b" * 64
    audit, contrasts = factor_ablations([a, b], [1, 4])
    assert not contrasts and len(audit[0]["changed_factors"]) == 2
    b["descriptor"]["temperature"] = 0.8
    audit, contrasts = factor_ablations([a, b], [1, 4])
    assert contrasts and audit[0]["factor"] == "checkpoint_sha256"
